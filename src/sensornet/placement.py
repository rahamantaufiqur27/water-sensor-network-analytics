"""Sensor placement in a water distribution network under a budget.

The approach is the impact-based formulation used in the water security
literature (Berry et al. 2006; Ostfeld et al. 2008): simulate a set of
contamination scenarios, record what each candidate sensor location would see
and when, and choose the locations that minimize the average damage done
before the first sensor responds.

Steps
-----
1. ``simulate_scenarios`` runs one EPANET water-quality simulation per
   scenario (an injection node and a start time) and returns, for every
   scenario and candidate node, the impact incurred if that node were the
   first sensor to detect it.
2. ``solve_optimal`` solves the resulting p-median problem with a knapsack
   budget as a mixed-integer linear program (HiGHS via SciPy).
3. ``solve_greedy`` and ``random_baseline`` give the comparison points.

Two impact measures are produced:

``time``  hours from the start of the injection to detection.
``mass``  mass of contaminant consumed at demand nodes before detection (kg).

A scenario that no sensor detects is charged the full-horizon impact.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass
class ScenarioSet:
    """Impact matrices for a set of contamination scenarios.

    ``impact[kind][a, i]`` is the impact of scenario ``a`` if candidate node
    ``i`` is the first to detect it, or ``inf`` if node ``i`` never sees it.
    ``undetected[kind][a]`` is the impact when nothing detects scenario ``a``.
    """

    nodes: list[str]
    scenarios: pd.DataFrame                      # injection_node, start_hour
    impact: dict[str, np.ndarray]
    undetected: dict[str, np.ndarray]
    meta: dict = field(default_factory=dict)

    @property
    def n_scenarios(self) -> int:
        return len(self.scenarios)

    def detectable(self) -> np.ndarray:
        """Scenarios that at least one candidate node can detect."""
        return np.isfinite(self.impact["time"]).any(axis=1)


def simulate_scenarios(network: str = "Net3", *, start_hours=(0, 12),
                       injection_hours: float = 12.0, mass_rate_kg_per_min: float = 0.1,
                       threshold_mg_per_l: float = 0.1, horizon_hours: float = 48.0,
                       report_minutes: int = 15, injection_nodes=None,
                       candidate_nodes=None) -> ScenarioSet:
    """Simulate one contamination scenario per injection node and start time.

    ``network`` is a WNTR library model name or a path to an EPANET INP file.
    By default every junction is both a possible injection point and a
    candidate sensor location.
    """
    import wntr
    from wntr.library import model_library

    path = model_library.get_filepath(network) if network in model_library.model_name_list else network

    def fresh():
        wn = wntr.network.WaterNetworkModel(path)
        last_start = max(start_hours)
        wn.options.time.duration = int((last_start + horizon_hours) * 3600)
        wn.options.time.report_timestep = report_minutes * 60
        wn.options.time.quality_timestep = min(wn.options.time.quality_timestep, 300)
        wn.options.quality.parameter = "CHEMICAL"
        for name in list(wn.source_name_list):
            wn.remove_source(name)
        for _, node in wn.nodes():
            node.initial_quality = 0.0
        return wn

    base = fresh()
    junctions = list(base.junction_name_list)
    injection_nodes = list(injection_nodes or junctions)
    candidates = list(candidate_nodes or junctions)

    workdir = tempfile.mkdtemp(prefix="sensornet_")
    prefix = os.path.join(workdir, "sim")

    # Hydraulics do not depend on the injection, so demand is taken from one run.
    hydraulic = wntr.sim.EpanetSimulator(base).run_sim(file_prefix=prefix)
    all_demand = hydraulic.node["demand"][junctions].clip(lower=0.0)
    step_s = report_minutes * 60

    rows, time_impact, mass_impact, time_miss, mass_miss = [], [], [], [], []
    for start in start_hours:
        for inj in injection_nodes:
            wn = fresh()
            wn.add_pattern("inj", wntr.network.elements.Pattern.binary_pattern(
                "inj", start_time=int(start * 3600),
                end_time=int((start + injection_hours) * 3600),
                step_size=wn.options.time.pattern_timestep,
                duration=wn.options.time.duration))
            # WNTR mass sources are in kg/s
            wn.add_source("src", inj, "MASS", mass_rate_kg_per_min / 60.0, "inj")
            quality = (wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=prefix)
                       .node["quality"])                                       # kg/m3
            t0, t1 = start * 3600, (start + horizon_hours) * 3600
            window = quality.loc[(quality.index >= t0) & (quality.index <= t1)]
            conc = window[candidates].to_numpy() * 1000.0                      # mg/L
            hours = (window.index.to_numpy() - t0) / 3600.0

            # cumulative mass consumed across all demand nodes (kg)
            consumed = (window[junctions].to_numpy()
                        * all_demand.loc[window.index].to_numpy() * step_s).sum(axis=1)
            cumulative = np.cumsum(consumed)

            seen = conc >= threshold_mg_per_l
            first = np.where(seen.any(axis=0), seen.argmax(axis=0), -1)
            t_row = np.where(first >= 0, hours[np.clip(first, 0, None)], np.inf)
            m_row = np.where(first >= 0, cumulative[np.clip(first, 0, None)], np.inf)

            rows.append((inj, start))
            time_impact.append(t_row)
            mass_impact.append(m_row)
            time_miss.append(horizon_hours)
            mass_miss.append(cumulative[-1])
    shutil.rmtree(workdir, ignore_errors=True)
    return ScenarioSet(
        nodes=candidates,
        scenarios=pd.DataFrame(rows, columns=["injection_node", "start_hour"]),
        impact={"time": np.array(time_impact), "mass": np.array(mass_impact)},
        undetected={"time": np.array(time_miss, dtype=float), "mass": np.array(mass_miss)},
        meta={"network": network, "injection_hours": injection_hours,
              "mass_rate_kg_per_min": mass_rate_kg_per_min,
              "threshold_mg_per_l": threshold_mg_per_l, "horizon_hours": horizon_hours},
    )


def evaluate(scenarios: ScenarioSet, sensors, kind: str = "time") -> dict:
    """Performance of a sensor set: mean impact and share of scenarios detected."""
    index = [scenarios.nodes.index(s) for s in sensors]
    miss = scenarios.undetected[kind]
    if index:
        best = scenarios.impact[kind][:, index].min(axis=1)
        detected = np.isfinite(best)
        per_scenario = np.where(detected, best, miss)
    else:
        detected = np.zeros(scenarios.n_scenarios, dtype=bool)
        per_scenario = miss.copy()
    return {
        "sensors": list(sensors),
        "mean_impact": float(per_scenario.mean()),
        "detected_fraction": float(detected.mean()),
        "per_scenario": per_scenario,
    }


def _costs(scenarios: ScenarioSet, cost) -> np.ndarray:
    if cost is None:
        return np.ones(len(scenarios.nodes))
    if isinstance(cost, dict):
        return np.array([float(cost.get(n, 1.0)) for n in scenarios.nodes])
    return np.asarray(cost, dtype=float)


def solve_optimal(scenarios: ScenarioSet, budget: float, *, kind: str = "time",
                  cost=None, time_limit: float = 120.0) -> dict:
    """Minimize mean impact subject to a total installation budget (exact MILP).

    Variables: ``s_i`` = 1 if a sensor is installed at node ``i``;
    ``x_ai`` = 1 if scenario ``a`` is first detected at node ``i``;
    ``u_a`` = 1 if scenario ``a`` goes undetected.

        minimize    sum_a ( sum_i d_ai x_ai + D_a u_a ) / A
        subject to  sum_i x_ai + u_a = 1        for every scenario a
                    x_ai <= s_i                 for every detecting pair (a, i)
                    sum_i c_i s_i <= budget

    Only pairs where node ``i`` actually detects scenario ``a`` get a variable,
    which keeps the model sparse. ``x`` and ``u`` are continuous: with binary
    ``s`` an optimal solution assigns each scenario to its best open sensor.
    """
    d = scenarios.impact[kind]
    miss = scenarios.undetected[kind]
    costs = _costs(scenarios, cost)
    n_nodes, n_scen = len(scenarios.nodes), scenarios.n_scenarios
    a_idx, i_idx = np.nonzero(np.isfinite(d))
    n_pairs = len(a_idx)
    # variable order: s (n_nodes) | x (n_pairs) | u (n_scen)
    n_var = n_nodes + n_pairs + n_scen
    objective = np.concatenate([np.zeros(n_nodes), d[a_idx, i_idx], miss]) / n_scen

    pair = np.arange(n_pairs)
    assign = sparse.coo_matrix(
        (np.ones(n_pairs + n_scen),
         (np.concatenate([a_idx, np.arange(n_scen)]),
          np.concatenate([n_nodes + pair, n_nodes + n_pairs + np.arange(n_scen)]))),
        shape=(n_scen, n_var))
    link = sparse.coo_matrix(
        (np.concatenate([np.ones(n_pairs), -np.ones(n_pairs)]),
         (np.concatenate([pair, pair]), np.concatenate([n_nodes + pair, i_idx]))),
        shape=(n_pairs, n_var))
    spend = sparse.coo_matrix((costs, (np.zeros(n_nodes, dtype=int), np.arange(n_nodes))),
                              shape=(1, n_var))
    constraints = [
        LinearConstraint(assign.tocsr(), 1.0, 1.0),
        LinearConstraint(link.tocsr(), -np.inf, 0.0),
        LinearConstraint(spend.tocsr(), 0.0, float(budget)),
    ]
    integrality = np.concatenate([np.ones(n_nodes), np.zeros(n_pairs + n_scen)])
    result = milp(objective, constraints=constraints, integrality=integrality,
                  bounds=Bounds(0.0, 1.0), options={"time_limit": time_limit})
    if result.x is None:
        raise RuntimeError(f"placement model failed: {result.message}")
    chosen = [scenarios.nodes[i] for i in np.flatnonzero(result.x[:n_nodes] > 0.5)]
    out = evaluate(scenarios, chosen, kind)
    out.update(method="optimal", budget=float(budget),
               cost=float(costs[[scenarios.nodes.index(c) for c in chosen]].sum()),
               proven_optimal=bool(result.status == 0))
    return out


def solve_greedy(scenarios: ScenarioSet, budget: float, *, kind: str = "time", cost=None) -> dict:
    """Add the sensor with the largest impact reduction per unit cost until the budget is spent."""
    d = scenarios.impact[kind]
    costs = _costs(scenarios, cost)
    current = scenarios.undetected[kind].astype(float).copy()
    chosen: list[int] = []
    remaining = float(budget)
    while True:
        gain = (current[:, None] - np.minimum(current[:, None], d)).mean(axis=0)
        ratio = np.where(costs <= remaining + 1e-9, gain / costs, -np.inf)
        ratio[chosen] = -np.inf
        best = int(np.argmax(ratio))
        if not np.isfinite(ratio[best]) or ratio[best] <= 0:
            break
        chosen.append(best)
        remaining -= costs[best]
        current = np.minimum(current, d[:, best])
    names = [scenarios.nodes[i] for i in chosen]
    out = evaluate(scenarios, names, kind)
    out.update(method="greedy", budget=float(budget), cost=float(costs[chosen].sum()))
    return out


def random_baseline(scenarios: ScenarioSet, budget: float, *, kind: str = "time", cost=None,
                    trials: int = 200, seed: int = 0) -> dict:
    """Mean performance of placements drawn at random until the budget is spent."""
    rng = np.random.default_rng(seed)
    costs = _costs(scenarios, cost)
    impacts, fractions = [], []
    for _ in range(trials):
        remaining, chosen = float(budget), []
        for i in rng.permutation(len(scenarios.nodes)):
            if costs[i] <= remaining + 1e-9:
                chosen.append(scenarios.nodes[i])
                remaining -= costs[i]
        result = evaluate(scenarios, chosen, kind)
        impacts.append(result["mean_impact"])
        fractions.append(result["detected_fraction"])
    return {"method": "random", "budget": float(budget),
            "mean_impact": float(np.mean(impacts)),
            "detected_fraction": float(np.mean(fractions)),
            "impact_p10": float(np.percentile(impacts, 10)),
            "impact_p90": float(np.percentile(impacts, 90))}


def criticality(scenarios: ScenarioSet, sensors, kind: str = "time") -> pd.Series:
    """How much the mean impact rises if each sensor, alone, goes out of service."""
    sensors = list(sensors)
    base = evaluate(scenarios, sensors, kind)["mean_impact"]
    loss = {s: evaluate(scenarios, [x for x in sensors if x != s], kind)["mean_impact"] - base
            for s in sensors}
    return pd.Series(loss, name="criticality").sort_values(ascending=False)

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from sensornet import placement as pl


def toy() -> pl.ScenarioSet:
    """Four scenarios, four candidate nodes, hand-checkable impacts (hours)."""
    inf = np.inf
    time = np.array([
        [1.0, 5.0, inf, inf],
        [inf, 2.0, 6.0, inf],
        [inf, inf, 1.0, 4.0],
        [3.0, inf, inf, 1.0],
    ])
    return pl.ScenarioSet(
        nodes=["A", "B", "C", "D"],
        scenarios=pd.DataFrame({"injection_node": list("ABCD"), "start_hour": 0}),
        impact={"time": time, "mass": time * 10},
        undetected={"time": np.full(4, 24.0), "mass": np.full(4, 240.0)},
    )


def brute_force(scenarios, budget, cost=None):
    costs = cost or {n: 1.0 for n in scenarios.nodes}
    best = (np.inf, ())
    for r in range(len(scenarios.nodes) + 1):
        for combo in itertools.combinations(scenarios.nodes, r):
            if sum(costs[c] for c in combo) <= budget:
                best = min(best, (pl.evaluate(scenarios, combo)["mean_impact"], combo))
    return best


def test_evaluate_counts_undetected_scenarios():
    result = pl.evaluate(toy(), ["A"])
    assert result["detected_fraction"] == 0.5
    assert result["mean_impact"] == pytest.approx((1 + 24 + 24 + 3) / 4)
    assert pl.evaluate(toy(), [])["mean_impact"] == 24.0


@pytest.mark.parametrize("budget", [1, 2, 3, 4])
def test_optimal_matches_brute_force(budget):
    best_value, _ = brute_force(toy(), budget)
    result = pl.solve_optimal(toy(), budget)
    assert result["proven_optimal"]
    assert result["mean_impact"] == pytest.approx(best_value)
    assert len(result["sensors"]) <= budget


def test_budget_respects_unequal_costs():
    cost = {"A": 1.0, "B": 3.0, "C": 1.0, "D": 3.0}
    best_value, _ = brute_force(toy(), 4, cost)
    result = pl.solve_optimal(toy(), 4, cost=cost)
    assert result["cost"] <= 4
    assert result["mean_impact"] == pytest.approx(best_value)


def test_greedy_never_beats_optimal_and_beats_random():
    scenarios = toy()
    for budget in (1, 2, 3):
        optimal = pl.solve_optimal(scenarios, budget)["mean_impact"]
        greedy = pl.solve_greedy(scenarios, budget)["mean_impact"]
        rand = pl.random_baseline(scenarios, budget, trials=200)["mean_impact"]
        assert optimal <= greedy + 1e-9
        assert greedy <= rand + 1e-9


def test_criticality_is_loss_when_a_sensor_fails():
    scenarios = toy()
    crit = pl.criticality(scenarios, ["A", "C"])
    base = pl.evaluate(scenarios, ["A", "C"])["mean_impact"]
    assert crit["A"] == pytest.approx(pl.evaluate(scenarios, ["C"])["mean_impact"] - base)
    assert (crit >= 0).all()


def test_simulation_on_epanet_example_network():
    scenarios = pl.simulate_scenarios("Net1", start_hours=(0,), horizon_hours=24)
    assert scenarios.n_scenarios == len(scenarios.nodes) == 9
    time = scenarios.impact["time"]
    # a sensor at the injection node sees it within the first reporting steps
    assert np.all(np.diag(time) <= 1.0)
    # nothing is detected before it is injected, and mass grows with time
    assert np.nanmin(time) >= 0
    finite = np.isfinite(time)
    assert np.all(scenarios.impact["mass"][finite] <= scenarios.undetected["mass"].max() + 1e-9)
    # consumed mass cannot exceed what was injected (0.1 kg/min for 12 h), within
    # the error of integrating on the reporting interval
    assert scenarios.undetected["mass"].max() <= 72.0 * 1.05
    one = pl.solve_optimal(scenarios, 1)
    two = pl.solve_optimal(scenarios, 2)
    assert two["mean_impact"] <= one["mean_impact"]

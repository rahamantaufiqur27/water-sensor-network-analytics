"""Reproduce every number and figure in the README.

    python experiments/run_all.py            # all three studies
    python experiments/run_all.py placement  # one of: placement, anomaly, schedule

Results are written to results/*.json and figures to docs/figures/.
The anomaly study downloads about 45 days of USGS data on first run and
caches it under data/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sensornet import classify, data, placement, schedule

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
BLUE, ORANGE, GREY = "#1565c0", "#ef6c00", "#757575"


def save(name: str, payload: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def placement_study(network: str = "Net3", budgets=(1, 2, 3, 4, 5, 6, 8, 10, 12)) -> dict:
    scenarios = placement.simulate_scenarios(network)
    rows = []
    for kind in ("time", "mass"):
        for budget in budgets:
            optimal = placement.solve_optimal(scenarios, budget, kind=kind)
            greedy = placement.solve_greedy(scenarios, budget, kind=kind)
            rand = placement.random_baseline(scenarios, budget, kind=kind, trials=500)
            rows.append({
                "objective": kind, "budget": budget,
                "optimal": optimal["mean_impact"], "optimal_detected": optimal["detected_fraction"],
                "optimal_sensors": optimal["sensors"], "proven_optimal": optimal["proven_optimal"],
                "greedy": greedy["mean_impact"], "random": rand["mean_impact"],
                "random_p10": rand["impact_p10"], "random_p90": rand["impact_p90"],
                "random_detected": rand["detected_fraction"],
            })
    table = pd.DataFrame(rows)

    # Unequal costs: a third of the nodes are three times as expensive to instrument.
    rng = np.random.default_rng(0)
    costly = set(rng.choice(scenarios.nodes, size=len(scenarios.nodes) // 3, replace=False))
    cost = {n: (3.0 if n in costly else 1.0) for n in scenarios.nodes}
    priced = placement.solve_optimal(scenarios, 8, cost=cost)
    priced_greedy = placement.solve_greedy(scenarios, 8, cost=cost)

    five = placement.solve_optimal(scenarios, 5)
    crit = placement.criticality(scenarios, five["sensors"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, kind, label in zip(axes, ("time", "mass"),
                               ("mean time to detection (h)", "mean mass consumed before detection (kg)")):
        part = table[table["objective"] == kind]
        ax.fill_between(part["budget"], part["random_p10"], part["random_p90"], color=GREY, alpha=0.2)
        ax.plot(part["budget"], part["random"], color=GREY, marker="o", label="random (mean, 10-90%)")
        ax.plot(part["budget"], part["greedy"], color=ORANGE, marker="o", label="greedy")
        ax.plot(part["budget"], part["optimal"], color=BLUE, marker="o", label="optimal (MILP)")
        ax.set_xlabel("sensors installed")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Sensor placement on {network}: {scenarios.n_scenarios} contamination scenarios")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "placement.png", dpi=150)
    plt.close(fig)

    out = {
        "network": network, "candidate_nodes": len(scenarios.nodes),
        "scenarios": scenarios.n_scenarios, "settings": scenarios.meta,
        "no_sensors": {k: float(v.mean()) for k, v in scenarios.undetected.items()},
        "curve": rows,
        "unequal_cost": {"budget": 8, "optimal": priced["mean_impact"],
                         "optimal_sensors": priced["sensors"], "optimal_cost": priced["cost"],
                         "greedy": priced_greedy["mean_impact"]},
        "criticality_budget5": {k: float(v) for k, v in crit.items()},
    }
    save("placement", out)
    return out


def anomaly_study(days: int = 45, per_class: int = 150) -> dict:
    stations = data.load_stations(days=days, cache_dir=ROOT / "data")
    if len(stations) < 2:
        raise RuntimeError("not enough complete stations were downloaded")
    X, meta = classify.build_dataset(stations, per_class=per_class, seed=0)
    result = classify.cross_validate(X, meta)
    model = classify.fit(X, meta)
    importance = classify.feature_importance(model, X)
    result["top_features"] = {k: float(v) for k, v in importance.head(10).items()}
    result["stations"] = sorted(stations)
    result["period"] = [str(min(f.index.min() for f in stations.values())),
                        str(max(f.index.max() for f in stations.values()))]

    # What the classifier says about the unmodified records.
    scans = []
    for site, frame in stations.items():
        scores = classify.scan(model, frame, step=4)
        if len(scores):
            scans.append(scores.assign(site=site))
    real = pd.concat(scans)
    verdict = real[["p_normal", "p_fault", "p_event"]].idxmax(axis=1).str[2:]
    result["unmodified_records"] = {
        "windows": int(len(real)),
        "share_by_verdict": {k: float(v) for k, v in verdict.value_counts(normalize=True).items()},
        "note": "The model here was fitted on windows drawn from these same stations.",
    }
    top = (real.assign(verdict=verdict).query("verdict == 'event'")
           .sort_values("p_event", ascending=False).reset_index())
    top["day"] = top["window_end"].dt.strftime("%Y-%m-%d")
    result["strongest_event_days"] = (top.drop_duplicates(["site", "day"]).head(8)
                                      [["site", "day", "p_event"]].to_dict("records"))

    matrix = np.array(result["confusion_matrix"], dtype=float)
    share = matrix / matrix.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), classify.LABELS)
    ax.set_yticks(range(3), classify.LABELS)
    ax.set_xlabel("classified as")
    ax.set_ylabel("actually")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{share[i, j]:.0%}\n({int(matrix[i, j])})", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black", fontsize=9)
    ax.set_title("Held-out stations")
    ax = axes[1]
    groups = ["normal", "fault", "event"]
    thr = [result["threshold_alarm"][f"alarm_rate_{g}"] for g in groups]
    clf = [result["classifier_as_event_alarm"][f"alarm_rate_{g}"] for g in groups]
    pos = np.arange(3)
    ax.bar(pos - 0.2, thr, 0.4, color=GREY, label="threshold alarm")
    ax.bar(pos + 0.2, clf, 0.4, color=BLUE, label="classifier says 'event'")
    for x, v in zip(np.r_[pos - 0.2, pos + 0.2], thr + clf):
        ax.text(x, v + 0.01, f"{v:.0%}", ha="center", fontsize=9)
    ax.set_xticks(pos, [f"{g} windows" for g in groups])
    ax.set_ylabel("share raised to an operator as an event")
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False)
    ax.set_title("Alarms by what actually happened")
    fig.tight_layout()
    fig.savefig(FIGURES / "fault_vs_event.png", dpi=150)
    plt.close(fig)
    save("anomaly", result)
    return result


def schedule_study() -> dict:
    """Twelve-sensor network on Net3, one crew, three working days.

    Criticality comes from the placement model. The fault probabilities are
    illustrative inputs (in operation they are the classifier's output for
    each sensor), fixed here so the example is reproducible.
    """
    scenarios = placement.simulate_scenarios("Net3")
    network = placement.solve_optimal(scenarios, 12)
    crit = placement.criticality(scenarios, network["sensors"])
    rng = np.random.default_rng(42)
    table = pd.DataFrame({
        "sensor": crit.index,
        "criticality": crit.to_numpy(),
        "p_fault": np.round(rng.beta(1.2, 3.0, len(crit)), 2),
        "service_hours": rng.choice([2.0, 3.0, 4.0, 6.0], len(crit)),
    })
    settings = {"crews": 1, "hours_per_day": 8.0, "days": 3}
    best = schedule.optimize_schedule(table, **settings)
    naive = schedule.rank_schedule(table, "p_fault", **settings)
    weighted = schedule.rank_schedule(table.assign(score=table.p_fault * table.criticality),
                                      "score", **settings)
    out = {
        "settings": settings, "sensors": table.to_dict("records"),
        "plans": {
            plan["method"]: {
                "risk_removed_fraction": plan["risk_removed_fraction"],
                "sensors_serviced": plan["sensors_serviced"],
                "hours_used_by_day": plan["hours_used_by_day"],
                "schedule": plan["schedule"].to_dict("records"),
            } for plan in (best, naive, weighted)},
    }
    save("schedule", out)
    return out


if __name__ == "__main__":
    wanted = sys.argv[1:] or ["placement", "anomaly", "schedule"]
    studies = {"placement": placement_study, "anomaly": anomaly_study, "schedule": schedule_study}
    for name in wanted:
        print(f"== {name} ==")
        summary = studies[name]()
        print(json.dumps({k: v for k, v in summary.items()
                          if k not in ("curve", "sensors", "plans", "confusion_matrix")},
                         indent=2, default=str)[:3000])

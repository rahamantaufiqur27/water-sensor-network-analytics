"""Quickstart: placement, fault-versus-event classification and scheduling.

    python examples/quickstart.py

Runs offline in well under a minute. The hydraulic network is the EPANET
example Net1 shipped with WNTR. All sensor records and service times below are
synthetic: they come from ``sensornet.data.synthetic_station`` or are fixed in
this script, and are not measurements.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from sensornet import classify, data, inject, placement, schedule


def main() -> None:
    # 1. Placement. One 12-hour injection at each of the nine Net1 junctions.
    #    simulate_scenarios keeps EPANET's scratch files in a temporary
    #    directory and removes it before returning.
    scenarios = placement.simulate_scenarios("Net1", start_hours=(0,), horizon_hours=24)
    budget = 3
    optimal = placement.solve_optimal(scenarios, budget)
    greedy = placement.solve_greedy(scenarios, budget)
    rand = placement.random_baseline(scenarios, budget, trials=100)
    crit = placement.criticality(scenarios, optimal["sensors"])
    print("== Placement (Net1, budget 3 sensors) ==")
    print(f"scenarios simulated:              {scenarios.n_scenarios}")
    print(f"optimal sensors:                  {optimal['sensors']}")
    print(f"mean detection time, optimal (h): {optimal['mean_impact']:.2f}")
    print(f"mean detection time, greedy (h):  {greedy['mean_impact']:.2f}")
    print(f"mean detection time, random (h):  {rand['mean_impact']:.2f}")
    print(f"share detected, optimal:          {optimal['detected_fraction']:.0%}")
    print("criticality (h added if lost):    "
          + ", ".join(f"{name}: {value:.2f}" for name, value in crit.items()))

    # 2. Fault versus event. Synthetic five-channel records with injected
    #    disturbances; each fold is scored on a station left out of training.
    stations = {f"synthetic-{i}": data.synthetic_station(days=14, seed=i) for i in range(3)}
    X, meta = classify.build_dataset(stations, per_class=20, seed=0)
    result = classify.cross_validate(X, meta)
    print("\n== Fault versus event (3 synthetic stations) ==")
    print(f"windows:                          {result['n_windows']}")
    print(f"held-out accuracy:                {result['accuracy']:.2f}")
    print("faults raised as events, threshold alarm: "
          f"{result['threshold_alarm']['alarm_rate_fault']:.0%}")
    print("faults raised as events, classifier:      "
          f"{result['classifier_as_event_alarm']['alarm_rate_fault']:.0%}")

    # Fault probability for each placed sensor: fit on all windows, then score
    # the latest window of one synthetic record per sensor. Two records get an
    # injected offset fault eight hours before their end: a small one on the
    # most critical sensor and a large one on the least critical sensor.
    model = classify.fit(X, meta)
    rng = np.random.default_rng(0)
    offsets = {crit.index[0]: 5, crit.index[-1]: 10}    # in channel scales
    p_fault = []
    for i, name in enumerate(crit.index):
        record = data.synthetic_station(days=10, seed=100 + i)
        if name in offsets:
            record, _ = inject.inject_fault(record, len(record) - 32, "offset", rng,
                                            inject.channel_scales(record),
                                            magnitude=offsets[name])
        p_fault.append(float(classify.scan(model, record, step=96)["p_fault"].iloc[-1]))

    # 3. Scheduling. Criticality from step 1, fault probability from step 2,
    #    service times fixed here. One crew, one 8-hour day.
    sensors = pd.DataFrame({"sensor": crit.index, "p_fault": np.round(p_fault, 2),
                            "criticality": crit.to_numpy(),
                            "service_hours": [6.0, 4.0, 4.0]})
    settings = {"crews": 1, "hours_per_day": 8.0, "days": 1}
    best = schedule.optimize_schedule(sensors, **settings)
    naive = schedule.rank_schedule(sensors, "p_fault", **settings)
    print("\n== Maintenance schedule (1 crew, one 8-hour day) ==")
    print(sensors.round(2).to_string(index=False))
    print("optimized plan:")
    print(best["schedule"].round(2).to_string(index=False))
    print(f"risk removed, optimized:          {best['risk_removed_fraction']:.1%}")
    print(f"risk removed, ranked by p_fault:  {naive['risk_removed_fraction']:.1%}")


if __name__ == "__main__":
    main()

"""Command line interface.

    sensornet place --network Net3 --budget 5
    sensornet classify --days 45
    sensornet schedule sensors.csv --crews 2 --days 5
"""

from __future__ import annotations

import argparse
import json

import pandas as pd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sensornet", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    place = sub.add_parser("place", help="choose sensor locations under a budget")
    place.add_argument("--network", default="Net3", help="WNTR model name or EPANET INP path")
    place.add_argument("--budget", type=float, default=5)
    place.add_argument("--objective", choices=["time", "mass"], default="time")

    cls = sub.add_parser("classify", help="evaluate fault-versus-event classification on USGS data")
    cls.add_argument("--days", type=int, default=45)
    cls.add_argument("--per-class", type=int, default=150)
    cls.add_argument("--cache", default="data")

    sch = sub.add_parser("schedule", help="build a maintenance schedule from a sensor table")
    sch.add_argument("sensors", help="CSV with columns sensor, p_fault, criticality, service_hours")
    sch.add_argument("--crews", type=int, default=1)
    sch.add_argument("--hours", type=float, default=8.0)
    sch.add_argument("--days", type=int, default=5)

    args = parser.parse_args(argv)
    if args.command == "place":
        from . import placement
        scenarios = placement.simulate_scenarios(args.network)
        best = placement.solve_optimal(scenarios, args.budget, kind=args.objective)
        rand = placement.random_baseline(scenarios, args.budget, kind=args.objective)
        crit = placement.criticality(scenarios, best["sensors"], args.objective)
        print(json.dumps({
            "sensors": best["sensors"], "mean_impact": best["mean_impact"],
            "detected_fraction": best["detected_fraction"],
            "random_placement_mean_impact": rand["mean_impact"],
            "criticality": {k: round(float(v), 4) for k, v in crit.items()},
        }, indent=2))
    elif args.command == "classify":
        from . import classify, data
        stations = data.load_stations(days=args.days, cache_dir=args.cache)
        X, meta = classify.build_dataset(stations, per_class=args.per_class)
        print(json.dumps(classify.cross_validate(X, meta), indent=2))
    else:
        from . import schedule
        plan = schedule.optimize_schedule(pd.read_csv(args.sensors, dtype={"sensor": str}),
                                          crews=args.crews, hours_per_day=args.hours,
                                          days=args.days)
        print(plan["schedule"].to_string(index=False))
        print(f"\nexpected risk removed: {plan['risk_removed_fraction']:.1%}"
              f" | hours used per day: {plan['hours_used_by_day']}")
        if plan["unschedulable"]:
            print("too long for one shift:", ", ".join(plan["unschedulable"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

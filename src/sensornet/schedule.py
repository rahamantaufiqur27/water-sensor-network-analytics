"""Maintenance scheduling: which sensors to service, on which day, with the crews available.

Every sensor has a probability that it is currently faulty (from the
classifier), a criticality (how much network performance is lost while it is
out, from the placement model) and a service time. Crews have a fixed number
of hours per day. The schedule maximizes the expected risk removed, counting a
visit on an earlier day as worth more because the sensor is back sooner:

    maximize    sum_i sum_d  p_i * c_i * (D - d) * y_id
    subject to  sum_d y_id <= 1                      each sensor at most once
                sum_i t_i * y_id <= crews * hours    each day's crew capacity

with ``y_id`` = 1 when sensor ``i`` is serviced on day ``d`` (d = 0 .. D-1).
A sensor whose service time exceeds a single crew shift is reported as
unschedulable rather than silently dropped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

REQUIRED = ("sensor", "p_fault", "criticality", "service_hours")


def _check(sensors: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in sensors.columns]
    if missing:
        raise ValueError(f"sensors table is missing columns: {missing}")
    if ((sensors["p_fault"] < 0) | (sensors["p_fault"] > 1)).any():
        raise ValueError("p_fault must be between 0 and 1")
    return sensors.reset_index(drop=True)


def risk_removed(sensors: pd.DataFrame, schedule: pd.DataFrame, days: int) -> float:
    """Expected risk-days removed by a schedule (same objective the optimizer uses)."""
    if schedule.empty:
        return 0.0
    merged = schedule.merge(sensors, on="sensor")
    return float((merged["p_fault"] * merged["criticality"] * (days - merged["day"])).sum())


def optimize_schedule(sensors: pd.DataFrame, *, crews: int = 1, hours_per_day: float = 8.0,
                      days: int = 5, time_limit: float = 60.0) -> dict:
    """Exact schedule by mixed-integer programming."""
    sensors = _check(sensors)
    n = len(sensors)
    capacity = crews * hours_per_day
    feasible = (sensors["service_hours"] <= hours_per_day).to_numpy()
    weight = (sensors["p_fault"] * sensors["criticality"]).to_numpy()
    hours = sensors["service_hours"].to_numpy(dtype=float)

    # variable y[i, d] at index i * days + d
    objective = -np.repeat(weight, days) * np.tile(days - np.arange(days), n)
    once = sparse.kron(sparse.eye(n), np.ones((1, days)), format="csr")
    daily = sparse.kron(hours.reshape(1, -1), sparse.eye(days), format="csr")
    upper = np.repeat(feasible.astype(float), days)
    result = milp(objective,
                  constraints=[LinearConstraint(once, 0, 1), LinearConstraint(daily, 0, capacity)],
                  integrality=np.ones(n * days), bounds=Bounds(0, upper),
                  options={"time_limit": time_limit})
    if result.x is None:
        raise RuntimeError(f"scheduling model failed: {result.message}")
    chosen = np.argwhere(result.x.reshape(n, days) > 0.5)
    schedule = pd.DataFrame({
        "day": chosen[:, 1], "sensor": sensors["sensor"].to_numpy()[chosen[:, 0]],
        "service_hours": hours[chosen[:, 0]], "priority": weight[chosen[:, 0]],
    }).sort_values(["day", "priority"], ascending=[True, False]).reset_index(drop=True)
    return _summary(sensors, schedule, days, capacity, feasible, "optimal")


def rank_schedule(sensors: pd.DataFrame, by: str = "p_fault", *, crews: int = 1,
                  hours_per_day: float = 8.0, days: int = 5) -> dict:
    """Baseline: work down a ranked list, filling each day in order.

    ``by="p_fault"`` is the common practice of visiting the sensors that look
    most broken first, without regard to how much each one matters.
    """
    sensors = _check(sensors)
    capacity = crews * hours_per_day
    feasible = (sensors["service_hours"] <= hours_per_day).to_numpy()
    order = sensors[feasible].sort_values(by, ascending=False)
    left = [capacity] * days
    rows = []
    for row in order.itertuples():
        for day in range(days):
            if row.service_hours <= left[day] + 1e-9:
                left[day] -= row.service_hours
                rows.append((day, row.sensor, row.service_hours, row.p_fault * row.criticality))
                break
    schedule = (pd.DataFrame(rows, columns=["day", "sensor", "service_hours", "priority"])
                .sort_values(["day", "priority"], ascending=[True, False]).reset_index(drop=True))
    return _summary(sensors, schedule, days, capacity, feasible, f"ranked by {by}")


def _summary(sensors, schedule, days, capacity, feasible, method) -> dict:
    used = schedule.groupby("day")["service_hours"].sum().reindex(range(days), fill_value=0.0)
    total = float((sensors["p_fault"] * sensors["criticality"]).sum() * days)
    removed = risk_removed(sensors, schedule, days)
    return {
        "method": method,
        "schedule": schedule,
        "risk_removed": removed,
        "risk_removed_fraction": removed / total if total else 0.0,
        "sensors_serviced": int(len(schedule)),
        "hours_used_by_day": used.round(2).tolist(),
        "capacity_per_day": float(capacity),
        "unschedulable": sensors.loc[~feasible, "sensor"].tolist(),
    }

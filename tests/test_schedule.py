from __future__ import annotations

import itertools

import pandas as pd
import pytest

from sensornet import schedule as sc


def sensors() -> pd.DataFrame:
    return pd.DataFrame({
        "sensor":        ["S1", "S2", "S3", "S4", "S5"],
        "p_fault":       [0.90, 0.80, 0.30, 0.60, 0.10],
        "criticality":   [0.2,  0.5,  6.0,  3.0,  9.0],
        "service_hours": [3.0,  3.0,  4.0,  4.0,  2.0],
    })


def brute_force(table, crews, hours, days):
    capacity = crews * hours
    best = 0.0
    options = [None] + list(range(days))
    for assignment in itertools.product(options, repeat=len(table)):
        load = [0.0] * days
        value = 0.0
        for row, day in zip(table.itertuples(), assignment):
            if day is None:
                continue
            load[day] += row.service_hours
            value += row.p_fault * row.criticality * (days - day)
        if max(load) <= capacity + 1e-9:
            best = max(best, value)
    return best


@pytest.mark.parametrize("days,hours", [(1, 8), (2, 8), (2, 4), (3, 6)])
def test_optimal_matches_brute_force(days, hours):
    table = sensors()
    result = sc.optimize_schedule(table, crews=1, hours_per_day=hours, days=days)
    assert result["risk_removed"] == pytest.approx(brute_force(table, 1, hours, days))
    assert max(result["hours_used_by_day"]) <= hours + 1e-9
    assert result["schedule"]["sensor"].is_unique


def test_optimal_is_at_least_as_good_as_ranking_by_fault_probability():
    table = sensors()
    best = sc.optimize_schedule(table, crews=1, hours_per_day=8, days=1)
    naive = sc.rank_schedule(table, "p_fault", crews=1, hours_per_day=8, days=1)
    assert best["risk_removed"] > naive["risk_removed"]
    # the naive plan spends the day on the two sensors that matter least
    assert set(naive["schedule"]["sensor"]) == {"S1", "S2", "S5"}
    assert "S3" in set(best["schedule"]["sensor"])


def test_oversized_job_is_reported_not_dropped_silently():
    table = sensors()
    table.loc[0, "service_hours"] = 12.0
    result = sc.optimize_schedule(table, crews=2, hours_per_day=8, days=2)
    assert result["unschedulable"] == ["S1"]
    assert "S1" not in set(result["schedule"]["sensor"])


def test_input_validation():
    with pytest.raises(ValueError):
        sc.optimize_schedule(sensors().drop(columns="criticality"))
    bad = sensors()
    bad.loc[0, "p_fault"] = 1.4
    with pytest.raises(ValueError):
        sc.optimize_schedule(bad)

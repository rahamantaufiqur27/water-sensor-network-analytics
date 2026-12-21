from __future__ import annotations

import numpy as np
import pytest

from sensornet import classify, data, inject
from sensornet import features as ft


@pytest.fixture(scope="module")
def station():
    return data.synthetic_station(days=20, seed=1)


def test_parse_station_handles_sentinels_and_duplicates():
    def series(code, values):
        points = [{"value": str(v), "dateTime": f"2026-03-01T00:{15 * i:02d}:00.000-06:00"}
                  for i, v in enumerate(values)]
        return {"variable": {"variableCode": [{"value": code}], "noDataValue": -999999.0},
                "values": [{"value": points}]}
    payload = {"value": {"timeSeries": [
        series("00010", [18.0, -999999.0, 18.2, 18.3]),
        series("00095", [450, 451, 452, 453]),
        series("99999", [1, 2, 3, 4]),           # a parameter this project does not use
    ]}}
    frame = data.parse_station(payload)
    assert list(frame.columns) == data.CHANNEL_NAMES
    assert str(frame.index[0]) == "2026-03-01 06:00:00"      # converted to UTC
    assert np.isnan(frame["temperature"].iloc[1])            # sentinel removed
    assert frame["conductance"].tolist() == [450, 451, 452, 453]


@pytest.mark.parametrize("kind", inject.FAULT_TYPES)
def test_faults_touch_only_their_channels(station, kind):
    rng = np.random.default_rng(0)
    scales = inject.channel_scales(station)
    start = len(station) - 40
    out, info = inject.inject_fault(station, start, kind, rng, scales, magnitude=8)
    changed = [c for c in station.columns if not np.allclose(out[c], station[c])]
    assert set(changed) <= set(info["channels"])
    assert out.iloc[:start].equals(station.iloc[:start])     # nothing before onset
    assert len(info["channels"]) == (5 if kind == "glitch" else 1)


def test_stuck_fault_repeats_last_value(station):
    rng = np.random.default_rng(3)
    start = len(station) - 60
    out, info = inject.inject_fault(station, start, "stuck", rng, inject.channel_scales(station))
    channel = info["channels"][0]
    assert (out[channel].iloc[start:start + 32] == station[channel].iloc[start - 1]).all()


def test_event_moves_several_channels_in_expected_directions(station):
    rng = np.random.default_rng(5)
    start = len(station) - 60
    out, info = inject.inject_event(station, start, rng, inject.channel_scales(station),
                                    magnitude=8)
    assert 2 <= len(info["channels"]) <= 4
    delta = (out - station).iloc[start:]
    for channel in info["channels"]:
        sign = inject.EVENT_SIGN[channel]
        if sign:
            assert np.sign(delta[channel].abs().max() * sign) == sign
            assert (delta[channel] * sign >= -1e-9).all()
    untouched = set(station.columns) - set(info["channels"])
    assert all(np.allclose(out[c], station[c]) for c in untouched)


def test_standardize_is_causal(station):
    """Changing the future must not change scores in the past."""
    z1, dz1 = ft.standardize(station)
    altered = station.copy()
    altered.iloc[-50:] += 100.0
    z2, dz2 = ft.standardize(altered)
    assert z1.iloc[:-50].equals(z2.iloc[:-50])
    assert dz1.iloc[:-50].equals(dz2.iloc[:-50])


def test_features_separate_spike_from_event(station):
    rng = np.random.default_rng(7)
    scales = inject.channel_scales(station)
    start = len(station) - 40
    spiked, _ = inject.inject_fault(station, start, "spike", rng, scales, magnitude=12)
    event, _ = inject.inject_event(station, start, rng, scales, magnitude=10)
    f_spike = ft.window_features(spiked, *ft.standardize(spiked), len(spiked))
    f_event = ft.window_features(event, *ft.standardize(event), len(event))
    f_clean = ft.window_features(station, *ft.standardize(station), len(station))
    assert f_spike["max_abs_dz_top1"] > 3 * f_clean["max_abs_dz_top1"]
    assert f_event["persist_hours_top1"] > f_spike["persist_hours_top1"]
    assert f_event["frac_two_or_more"] > f_spike["frac_two_or_more"]


def test_classifier_generalizes_to_unseen_stations():
    stations = {f"s{i}": data.synthetic_station(days=14, seed=i) for i in range(4)}
    X, meta = classify.build_dataset(stations, per_class=40, seed=0)
    assert len(X) == len(meta) == 4 * 3 * 40
    assert set(meta["label"]) == set(classify.LABELS)
    result = classify.cross_validate(X, meta)
    assert result["n_stations"] == 4
    assert result["accuracy"] > 0.8
    assert np.array(result["confusion_matrix"]).sum() == len(X)
    # the classifier must send fewer faults to operators as "events" than a threshold does
    assert (result["classifier_as_event_alarm"]["alarm_rate_fault"]
            < result["threshold_alarm"]["alarm_rate_fault"])


def test_scan_returns_probabilities(station):
    stations = {f"s{i}": data.synthetic_station(days=12, seed=10 + i) for i in range(2)}
    X, meta = classify.build_dataset(stations, per_class=20, seed=0)
    model = classify.fit(X, meta)
    scores = classify.scan(model, station, step=16)
    assert len(scores) > 0
    assert np.allclose(scores.sum(axis=1), 1.0)
    assert set(scores.columns) == {"p_normal", "p_fault", "p_event"}

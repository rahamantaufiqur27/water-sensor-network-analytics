"""Window features for telling instrument faults from water-quality events.

Two standardized signals are computed for every channel, using only past data
so the same code can run online:

``z``   departure from the trailing 24-hour median, in robust standard
        deviations of that departure over the trailing week. Sees offsets,
        drift and sustained events.
``dz``  step between consecutive readings, in robust standard deviations of
        such steps over the trailing week. Sees spikes and abrupt onsets.

A 24-hour window is then summarized by per-channel statistics and by how the
channels behave together. The per-channel statistics are reduced to their
largest, second-largest and mean values across channels, so the classifier
learns "one channel misbehaves" versus "several move together" without being
tied to which channel it is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .inject import SCALE_FLOOR

DAY = 96           # samples
WEEK = 7 * DAY
WINDOW = DAY       # classification window length
HISTORY = WEEK + DAY  # samples needed before a window for stable scaling


def standardize(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causal robust z-scores of level (``z``) and of step changes (``dz``)."""
    baseline = frame.rolling(DAY, min_periods=DAY // 2).median()
    residual = frame - baseline
    spread = 1.4826 * residual.abs().rolling(WEEK, min_periods=DAY).median()
    step = frame.diff()
    step_spread = 1.4826 * step.abs().rolling(WEEK, min_periods=DAY).median()
    floor = pd.Series({c: SCALE_FLOOR[c] for c in frame.columns})
    # Scale from the period that ended a day earlier, so a disturbance inside
    # the window does not inflate the yardstick it is measured against.
    z = residual / spread.shift(DAY).clip(lower=floor, axis=1)
    dz = step / step_spread.shift(DAY).clip(lower=floor / 4, axis=1)
    return z, dz


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for flag in mask:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


PER_CHANNEL = ("max_abs_z", "frac_z3", "max_abs_dz", "n_dz6", "flat_hours",
               "level_shift", "trend", "persist_hours")


def window_features(frame: pd.DataFrame, z: pd.DataFrame, dz: pd.DataFrame,
                    end: int) -> dict[str, float]:
    """Features of the 24-hour window ending at row ``end`` (exclusive)."""
    lo = end - WINDOW
    raw = frame.iloc[lo:end].to_numpy()
    zw = np.nan_to_num(z.iloc[lo:end].to_numpy())
    dzw = np.nan_to_num(dz.iloc[lo:end].to_numpy())
    n_channels = zw.shape[1]
    exceed = np.abs(zw) > 3.0
    x = np.arange(WINDOW) - WINDOW / 2

    per = {name: np.zeros(n_channels) for name in PER_CHANNEL}
    onsets = []
    for c in range(n_channels):
        per["max_abs_z"][c] = np.abs(zw[:, c]).max()
        per["frac_z3"][c] = exceed[:, c].mean()
        per["max_abs_dz"][c] = np.abs(dzw[:, c]).max()
        per["n_dz6"][c] = (np.abs(dzw[:, c]) > 6.0).sum()
        per["flat_hours"][c] = _longest_run(np.diff(raw[:, c]) == 0) / 4.0
        per["level_shift"][c] = abs(np.median(zw[-8:, c]) - np.median(zw[:8, c]))
        per["trend"][c] = abs(np.polyfit(x, zw[:, c], 1)[0]) * WINDOW
        per["persist_hours"][c] = _longest_run(exceed[:, c]) / 4.0
        if exceed[:, c].any():
            onsets.append(int(exceed[:, c].argmax()))

    features: dict[str, float] = {}
    for name, values in per.items():
        ordered = np.sort(values)[::-1]
        features[f"{name}_top1"] = float(ordered[0])
        features[f"{name}_top2"] = float(ordered[1])
        features[f"{name}_mean"] = float(values.mean())

    together = exceed.sum(axis=1)
    features["channels_exceeding"] = float(exceed.any(axis=0).sum())
    features["max_concurrent"] = float(together.max())
    features["frac_two_or_more"] = float((together >= 2).mean())
    features["onset_spread_hours"] = float(np.ptp(onsets) / 4.0) if len(onsets) >= 2 else -1.0
    big_steps = (np.abs(dzw) > 6.0).sum(axis=1)
    features["max_concurrent_steps"] = float(big_steps.max())
    top = np.sort(per["max_abs_z"])[::-1]
    features["z_top2_over_top1"] = float(top[1] / top[0]) if top[0] > 0 else 0.0
    return features


def threshold_alarm(z: pd.DataFrame, end: int, level: float = 4.0, run: int = 2) -> bool:
    """Conventional alarm: any channel beyond ``level`` for ``run`` consecutive readings."""
    zw = np.nan_to_num(z.iloc[end - WINDOW:end].to_numpy())
    return any(_longest_run(np.abs(zw[:, c]) > level) >= run for c in range(zw.shape[1]))

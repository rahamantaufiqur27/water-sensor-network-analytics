"""Simulated instrument faults and water-quality events, written onto real records.

Open sensor archives carry no labels saying "this was a fouled probe" or "this
was a contaminant slug", so labelled examples are made the way the event
detection literature makes them: take real background data and superimpose
disturbances of known type, size and timing.

Magnitudes are expressed in multiples of each channel's own robust variability
at that station, so a "4 sigma" disturbance is equally hard to see on a quiet
channel and a noisy one.

Instrument faults
    spike    one to three samples far from the signal, one channel
    stuck    one channel repeats its last value
    drift    one channel ramps away steadily (fouling, calibration decay)
    offset   one channel shifts by a constant (recalibration, bad swap)
    glitch   a single-sample jump on every channel at once (logger or power)

Water-quality event
    A slug passing the sonde: two to four channels respond together, rising
    over tens of minutes, holding, then relaxing exponentially. Conductance
    and turbidity rise, dissolved oxygen falls, pH moves either way.

``glitch`` exists so that "several channels moved" cannot be used as a
shortcut for "event": telling the two apart requires the shape in time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CHANNEL_NAMES

STEPS_PER_HOUR = 4
FAULT_TYPES = ("spike", "stuck", "drift", "offset", "glitch")

# Direction each channel moves during a contamination-like event (0 = either).
EVENT_SIGN = {"temperature": 0, "conductance": +1, "dissolved_oxygen": -1,
              "ph": 0, "turbidity": +1}
# Channels that can take part in an event; temperature is the least responsive.
EVENT_WEIGHTS = {"temperature": 0.3, "conductance": 1.0, "dissolved_oxygen": 1.0,
                 "ph": 0.8, "turbidity": 1.0}
# Smallest scale used for any channel, so flat records still get a visible change.
SCALE_FLOOR = {"temperature": 0.05, "conductance": 2.0, "dissolved_oxygen": 0.05,
               "ph": 0.02, "turbidity": 0.3}
LOWER_BOUND = {"temperature": -1.0, "conductance": 0.0, "dissolved_oxygen": 0.0,
               "ph": 0.0, "turbidity": 0.0}


def channel_scales(frame: pd.DataFrame) -> pd.Series:
    """Robust variability of each channel around its own 24-hour median."""
    residual = frame - frame.rolling(96, min_periods=24).median()
    mad = (residual - residual.median()).abs().median()
    scale = 1.4826 * mad
    return pd.Series({c: max(float(scale[c]) if np.isfinite(scale[c]) else 0.0, SCALE_FLOOR[c])
                      for c in frame.columns})


def _sign(rng, preferred: int) -> int:
    return preferred if preferred else int(rng.choice([-1, 1]))


def inject_fault(frame: pd.DataFrame, start: int, kind: str, rng, scales: pd.Series,
                 magnitude: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Return a copy of ``frame`` with one fault starting at row ``start``."""
    out = frame.copy()
    n = len(out)
    k = float(magnitude if magnitude is not None else rng.uniform(4, 12))
    channel = str(rng.choice(CHANNEL_NAMES))
    col = out.columns.get_loc(channel)
    sign = int(rng.choice([-1, 1]))
    info = {"label": "fault", "kind": kind, "channels": [channel], "magnitude": k,
            "start": int(start)}
    if kind == "spike":
        length = int(rng.integers(1, 4))
        out.iloc[start:start + length, col] += sign * k * scales[channel]
    elif kind == "stuck":
        length = int(rng.integers(8, 24) * STEPS_PER_HOUR)
        out.iloc[start:min(start + length, n), col] = out.iloc[start - 1, col]
        info["duration_h"] = length / STEPS_PER_HOUR
    elif kind == "drift":
        length = int(rng.integers(8, 24) * STEPS_PER_HOUR)
        end = min(start + length, n)
        ramp = np.linspace(0, 1, length)[: end - start]
        out.iloc[start:end, col] += sign * k * scales[channel] * ramp
        out.iloc[end:, col] += sign * k * scales[channel] * ramp[-1]  # stays off until serviced
        info["duration_h"] = length / STEPS_PER_HOUR
    elif kind == "offset":
        out.iloc[start:, col] += sign * k * scales[channel]
    elif kind == "glitch":
        info["channels"] = list(CHANNEL_NAMES)
        for name in CHANNEL_NAMES:
            c = out.columns.get_loc(name)
            out.iloc[start, c] += int(rng.choice([-1, 1])) * k * scales[name]
    else:
        raise ValueError(f"unknown fault type {kind!r}")
    for name in info["channels"]:
        c = out.columns.get_loc(name)
        out.iloc[:, c] = out.iloc[:, c].clip(lower=LOWER_BOUND[name])
    return out, info


def event_shape(n_steps: int, rise: int, hold: int, decay: float) -> np.ndarray:
    """Unit response: linear rise, plateau, exponential recovery."""
    shape = np.zeros(n_steps)
    for i in range(n_steps):
        if i < rise:
            shape[i] = (i + 1) / rise
        elif i < rise + hold:
            shape[i] = 1.0
        else:
            shape[i] = np.exp(-(i - rise - hold + 1) / decay)
    return shape


def inject_event(frame: pd.DataFrame, start: int, rng, scales: pd.Series,
                 magnitude: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Return a copy of ``frame`` with one multi-channel event starting at ``start``."""
    out = frame.copy()
    k = float(magnitude if magnitude is not None else rng.uniform(3, 10))
    weights = np.array([EVENT_WEIGHTS[c] for c in CHANNEL_NAMES])
    n_channels = int(rng.integers(2, 5))
    chosen = list(rng.choice(CHANNEL_NAMES, size=n_channels, replace=False,
                             p=weights / weights.sum()))
    rise = int(rng.integers(2, 7))                       # 30 to 90 minutes
    hold = int(rng.integers(1, 6) * STEPS_PER_HOUR)      # 1 to 5 hours
    decay = float(rng.uniform(1, 4) * STEPS_PER_HOUR)
    length = min(len(out) - start, rise + hold + int(5 * decay))
    shape = event_shape(length, rise, hold, decay)
    for name in chosen:
        c = out.columns.get_loc(name)
        lag = int(rng.integers(0, 2))                    # channels respond within 15 min
        response = _sign(rng, EVENT_SIGN[name]) * k * rng.uniform(0.6, 1.0) * scales[name]
        segment = shape[: length - lag] * response
        out.iloc[start + lag:start + length, c] += segment
        out.iloc[:, c] = out.iloc[:, c].clip(lower=LOWER_BOUND[name])
    return out, {"label": "event", "kind": "event", "channels": chosen, "magnitude": k,
                 "start": int(start), "duration_h": length / STEPS_PER_HOUR}

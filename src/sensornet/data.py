"""Multi-parameter sonde records from USGS NWIS, as regular 15-minute tables.

Service documentation: https://waterservices.usgs.gov/docs/instantaneous-values/
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

IV_URL = "https://waterservices.usgs.gov/nwis/iv/"

CHANNELS = {
    "00010": "temperature",        # degC
    "00095": "conductance",        # uS/cm at 25 degC
    "00300": "dissolved_oxygen",   # mg/L
    "00400": "ph",
    "63680": "turbidity",          # FNU
}
CHANNEL_NAMES = list(CHANNELS.values())

# Texas stream stations that report all five parameters.
DEFAULT_SITES = [
    "08047050", "08048000", "08049500", "08057000", "08057410", "08062500",
    "08065350", "08067000", "08068000", "08068500", "08069500", "08070200",
    "08105891", "08171290", "08181500", "08181800", "08188060", "08188500",
]


def _get(params: dict, retries: int = 5) -> dict:
    last = None
    for attempt in range(retries):
        try:
            resp = requests.get(IV_URL, params=params, timeout=300,
                                headers={"User-Agent": "sensornet/0.1 (research)"})
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            last = exc
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"USGS request failed: {last}")


def parse_station(payload: dict) -> pd.DataFrame:
    """One station's payload -> 15-minute table, one column per channel (UTC index)."""
    columns = {}
    for series in payload.get("value", {}).get("timeSeries", []):
        code = series["variable"]["variableCode"][0]["value"]
        if code not in CHANNELS:
            continue
        no_data = series["variable"].get("noDataValue")
        points = [p for block in series.get("values", []) for p in block.get("value", [])]
        if not points:
            continue
        values = pd.to_numeric(pd.Series([p["value"] for p in points]), errors="coerce")
        stamps = pd.to_datetime([p["dateTime"] for p in points], utc=True)
        column = pd.Series(values.to_numpy(), index=stamps)
        column = column[column != no_data]
        column = column.groupby(level=0).median().resample("15min").median()
        name = CHANNELS[code]
        # co-located sensors for the same parameter: keep the fuller record
        if name not in columns or column.count() > columns[name].count():
            columns[name] = column
    if not columns:
        return pd.DataFrame(columns=CHANNEL_NAMES)
    frame = pd.DataFrame(columns).reindex(columns=CHANNEL_NAMES)
    frame.index = frame.index.tz_localize(None)
    return frame


def fetch_station(site: str, days: int) -> pd.DataFrame:
    payload = _get({"format": "json", "sites": site, "period": f"P{int(days)}D",
                    "parameterCd": ",".join(CHANNELS)})
    return parse_station(payload)


def clean(frame: pd.DataFrame, max_gap_steps: int = 8) -> pd.DataFrame:
    """Interpolate across gaps, filling at most the first two hours (8 samples) of each."""
    return frame.interpolate(limit=max_gap_steps, limit_area="inside")


def load_stations(sites=None, days: int = 45, cache_dir: str | Path = "data",
                  min_complete: float = 0.85) -> dict[str, pd.DataFrame]:
    """Download (or read from cache) and keep stations with enough complete rows."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for site in sites or DEFAULT_SITES:
        path = cache / f"usgs_{site}_{days}d.csv.gz"
        if path.exists():
            frame = pd.read_csv(path, index_col=0, parse_dates=True)
        else:
            frame = fetch_station(site, days)
            frame.to_csv(path)
        frame = clean(frame.astype(float))
        if len(frame) and set(CHANNEL_NAMES) <= set(frame.columns):
            complete = frame[CHANNEL_NAMES].notna().all(axis=1).mean()
            if complete >= min_complete:
                out[site] = frame[CHANNEL_NAMES]
    return out


def synthetic_station(days: int = 30, seed: int = 0) -> pd.DataFrame:
    """A plausible five-channel record for tests and offline demos (not real data)."""
    rng = np.random.default_rng(seed)
    n = days * 96
    t = np.arange(n) / 96.0
    daily = np.sin(2 * np.pi * (t - 0.3))
    walk = lambda scale: np.cumsum(rng.normal(0, scale, n))  # noqa: E731
    frame = pd.DataFrame({
        "temperature": 18 + 2.5 * daily + walk(0.02) + rng.normal(0, 0.05, n),
        "conductance": 450 + walk(0.8) + rng.normal(0, 2.0, n),
        "dissolved_oxygen": 8.5 + 1.0 * daily + walk(0.01) + rng.normal(0, 0.05, n),
        "ph": 7.8 + 0.1 * daily + walk(0.002) + rng.normal(0, 0.01, n),
        "turbidity": np.abs(12 + walk(0.08) + rng.normal(0, 0.6, n)),
    }, index=pd.date_range("2026-01-01", periods=n, freq="15min"))
    return frame

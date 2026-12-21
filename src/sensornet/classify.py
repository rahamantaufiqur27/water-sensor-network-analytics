"""Train and evaluate the three-way classifier: normal, instrument fault, water-quality event.

Evaluation holds out whole stations: the model is always scored on stations it
has never seen, which is the situation a utility is in when it adds a sensor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

from . import features as ft
from . import inject

LABELS = ["normal", "fault", "event"]


def _segment(frame: pd.DataFrame, end: int) -> pd.DataFrame | None:
    lo = end - ft.HISTORY - ft.WINDOW
    if lo < 0 or end > len(frame):
        return None
    segment = frame.iloc[lo:end]
    return None if segment.isna().any().any() else segment


def build_dataset(stations: dict[str, pd.DataFrame], per_class: int = 150,
                  seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make labelled windows from every station.

    Each sample is a 24-hour window with eight days of history before it. For
    faults and events the disturbance begins 2 to 18 hours before the window
    ends, so the classifier sees both early and well-developed cases.
    Returns the feature table and a matching table of labels and metadata.
    """
    rng = np.random.default_rng(seed)
    rows, meta = [], []
    for site, frame in stations.items():
        scales = inject.channel_scales(frame)
        n = len(frame)
        first_end = ft.HISTORY + ft.WINDOW
        if n <= first_end + 1:
            continue
        plan = (["normal"] * per_class + ["event"] * per_class
                + [inject.FAULT_TYPES[i % len(inject.FAULT_TYPES)] for i in range(per_class)])
        for kind in plan:
            for _ in range(20):                       # retry when the slice has gaps
                end = int(rng.integers(first_end, n + 1))
                segment = _segment(frame, end)
                if segment is not None:
                    break
            else:
                continue
            lead = int(rng.integers(8, 73))           # samples between onset and window end
            start = len(segment) - lead
            if kind == "normal":
                info = {"label": "normal", "kind": "normal", "magnitude": 0.0}
            elif kind == "event":
                segment, info = inject.inject_event(segment, start, rng, scales)
            else:
                segment, info = inject.inject_fault(segment, start, kind, rng, scales)
            z, dz = ft.standardize(segment)
            feats = ft.window_features(segment, z, dz, len(segment))
            rows.append(feats)
            meta.append({"site": site, "label": info["label"], "kind": info["kind"],
                         "magnitude": info["magnitude"], "lead_hours": lead / 4.0,
                         "threshold_alarm": ft.threshold_alarm(z, len(segment))})
    return pd.DataFrame(rows), pd.DataFrame(meta)


def make_model(seed: int = 0) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                  class_weight="balanced", n_jobs=-1, random_state=seed)


def cross_validate(X: pd.DataFrame, meta: pd.DataFrame, seed: int = 0) -> dict:
    """Station-held-out evaluation, compared with a conventional threshold alarm."""
    groups = meta["site"].to_numpy()
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise ValueError("need at least two stations to hold one out")
    predicted = np.empty(len(X), dtype=object)
    for train, test in GroupKFold(n_splits=min(5, n_groups)).split(X, meta["label"], groups):
        model = make_model(seed).fit(X.iloc[train], meta["label"].iloc[train])
        predicted[test] = model.predict(X.iloc[test])
    truth = meta["label"].to_numpy()
    matrix = confusion_matrix(truth, predicted, labels=LABELS)

    per_class = {}
    for i, label in enumerate(LABELS):
        tp = matrix[i, i]
        per_class[label] = {
            "precision": float(tp / matrix[:, i].sum()) if matrix[:, i].sum() else 0.0,
            "recall": float(tp / matrix[i].sum()) if matrix[i].sum() else 0.0,
            "n": int(matrix[i].sum()),
        }
    scored = meta.assign(predicted=predicted)
    faults = scored[scored["label"] == "fault"]
    events = scored[scored["label"] == "event"].copy()
    normal = scored[scored["label"] == "normal"]
    events["size"] = pd.cut(events["magnitude"], [0, 4, 6, 8, 100],
                            labels=["3-4", "4-6", "6-8", "8-10"])

    return {
        "n_windows": int(len(X)),
        "n_stations": int(n_groups),
        "accuracy": float((truth == predicted).mean()),
        "labels": LABELS,
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
        "fault_recall_by_kind": {
            kind: float((part["predicted"] == "fault").mean())
            for kind, part in faults.groupby("kind")},
        "fault_called_event_by_kind": {
            kind: float((part["predicted"] == "event").mean())
            for kind, part in faults.groupby("kind")},
        "event_recall_by_magnitude": {
            str(size): float((part["predicted"] == "event").mean())
            for size, part in events.groupby("size", observed=True)},
        # A threshold alarm cannot say what it saw, so every alarm on a fault
        # is a false water-quality alarm sent to an operator.
        "threshold_alarm": {
            "alarm_rate_normal": float(normal["threshold_alarm"].mean()),
            "alarm_rate_fault": float(faults["threshold_alarm"].mean()),
            "alarm_rate_event": float(events["threshold_alarm"].mean()),
        },
        "classifier_as_event_alarm": {
            "alarm_rate_normal": float((normal["predicted"] == "event").mean()),
            "alarm_rate_fault": float((faults["predicted"] == "event").mean()),
            "alarm_rate_event": float((events["predicted"] == "event").mean()),
        },
    }


def fit(X: pd.DataFrame, meta: pd.DataFrame, seed: int = 0) -> RandomForestClassifier:
    return make_model(seed).fit(X, meta["label"])


def feature_importance(model: RandomForestClassifier, X: pd.DataFrame) -> pd.Series:
    return pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)


def scan(model: RandomForestClassifier, frame: pd.DataFrame, step: int = 4) -> pd.DataFrame:
    """Slide the classifier over an unmodified record, one window every ``step`` samples."""
    z, dz = ft.standardize(frame)
    complete = frame.notna().all(axis=1).to_numpy()
    rows, ends = [], []
    for end in range(ft.HISTORY + ft.WINDOW, len(frame) + 1, step):
        if not complete[end - ft.HISTORY - ft.WINDOW:end].all():
            continue
        rows.append(ft.window_features(frame, z, dz, end))
        ends.append(frame.index[end - 1])
    if not rows:
        return pd.DataFrame(columns=["p_" + c for c in model.classes_])
    proba = model.predict_proba(pd.DataFrame(rows)[list(model.feature_names_in_)])
    return pd.DataFrame(proba, index=pd.DatetimeIndex(ends, name="window_end"),
                        columns=["p_" + c for c in model.classes_])

"""S7: event-based scoring, no point-adjust.

An incident is detected if an alert starts in [onset, end + grace). An alert that starts
inside no such window of its station is a false alert.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sa_adwin.contracts import STEPS_PER_DAY
from sa_adwin.data.inject import is_peak

GRACE_MIN = 15
# Shapes that reach >= 92% of their full drop in the first reading. Pooled recall weights
# them 3:2 over gradual ones, which favours abrupt-change detectors; recall_balanced
# weights the two groups equally (F13).
ABRUPT_SHAPES = ("step", "stop_and_go", "jam")


def match(
    alerts: pd.DataFrame, labels: pd.DataFrame, grace_min: float = GRACE_MIN
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(labels + detected, latency_min), (alerts + matched)."""
    grace = pd.Timedelta(minutes=grace_min)
    labels, alerts = labels.reset_index(drop=True), alerts.reset_index(drop=True)
    latency = np.full(len(labels), np.nan)
    matched = np.zeros(len(alerts), dtype=bool)
    at = alerts["ts"].to_numpy("datetime64[ns]")
    by_station = {s: np.asarray(i) for s, i in alerts.groupby("station").indices.items()}
    for k, inc in enumerate(labels.itertuples()):
        idx = by_station.get(inc.station, np.array([], dtype=int))
        lo, hi = np.datetime64(inc.onset, "ns"), np.datetime64(inc.end + grace, "ns")
        hits = idx[(at[idx] >= lo) & (at[idx] < hi)]
        matched[hits] = True
        if len(hits):
            latency[k] = (at[hits].min() - lo) / np.timedelta64(1, "m")
    return (
        labels.assign(detected=~np.isnan(latency), latency_min=latency),
        alerts.assign(matched=matched),
    )


def station_days(stream: pd.DataFrame) -> tuple[float, float]:
    """(days, days' worth of weekday-peak readings) across all stations in the stream."""
    seen = stream.dropna(subset=["speed"])
    peak_steps = int(is_peak(pd.DatetimeIndex(seen["ts"])).sum())
    return len(seen) / STEPS_PER_DAY, peak_steps / 96  # 96 peak steps (8 h) per weekday


def score(incidents: pd.DataFrame, alerts: pd.DataFrame, days: float, peak_days: float) -> dict:
    """Headline metrics from the two frames `match` returns."""
    false = alerts[~alerts["matched"]]
    n_peak = int(is_peak(pd.DatetimeIndex(false["ts"])).sum())
    lat = incidents["latency_min"].dropna()
    abrupt = incidents["shape"].isin(ABRUPT_SHAPES)
    return {
        "incidents": len(incidents),
        "detected": int(incidents["detected"].sum()),
        "incidents_abrupt": int(abrupt.sum()),
        "detected_abrupt": int(incidents.loc[abrupt, "detected"].sum()),
        "alerts": len(alerts),
        "false_alerts": len(false),
        "recall": incidents["detected"].mean() if len(incidents) else np.nan,
        "precision": alerts["matched"].mean() if len(alerts) else np.nan,
        "fa_per_station_day": len(false) / days,
        "fa_per_station_day_peak": n_peak / peak_days if peak_days else np.nan,
        "latency_median": lat.median(),
        "latency_p90": lat.quantile(0.9),
    }


def breakdown(incidents: pd.DataFrame, points: dict[str, float]) -> pd.DataFrame:
    """Recall by incident factor, and median latency for sudden drops (G3), at chosen points.

    `incidents` is per-incident output with method and knob value; `points` maps each
    method to the knob value of its operating point.
    """
    at = pd.concat(
        [incidents[(incidents["method"] == m) & np.isclose(incidents["value"], v)]
         for m, v in points.items()]
    )  # fmt: skip
    minutes = (pd.to_datetime(at["end"]) - pd.to_datetime(at["onset"])).dt.total_seconds() / 60
    at = at.assign(duration=minutes.astype(int).astype(str) + " min")
    at["peak"] = at["peak"].map({True: "peak", False: "off-peak"})
    at["severity"] = (at["severity"] * 100).round().astype(int).astype(str) + "%"
    parts = [at.pivot_table(index="method", columns=f, values="detected", aggfunc="mean")
             for f in ("shape", "severity", "duration", "peak")]  # fmt: skip
    step = at[at["shape"] == "step"].groupby("method")["latency_min"]
    g3 = pd.DataFrame(
        {"step_latency_median": step.median(), "step_latency_p90": step.quantile(0.9)}
    )
    return pd.concat(parts + [g3], axis=1).reindex(list(points))

"""S3: inject synthetic incidents into a split and write the ground-truth labels.

Each incident lowers speed for its duration following one of five drop shapes,
then recovers linearly over `recovery_steps`:

    step         sudden drop to (1 - s), flat until the end
    ramp         drop builds over 15 min (3 steps), then flat
    queue        drop deepens as the queue grows, from s/3 to s at the end
    stop_and_go  drop alternates between s and s/2 every step (shockwaves)
    jam          speed pulled down to a fixed jam speed, (1 - s) x free-flow speed,
                 but always at least s/2 lower than it was (so incidents on already
                 slow rush-hour traffic stay visible)

Severity, duration and shape are balanced per station (each value used equally
often, order shuffled by the seed). Half the incidents start in weekday peaks
(6-10 AM, 3-7 PM). Incidents at one station are at least `min_gap_hours` apart,
and never touch missing or gap-filled (imputed) readings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sa_adwin.contracts import LABEL_COLUMNS, STEP_MINUTES

PEAK_HOURS = [(6, 10), (15, 19)]
SHAPES = ("step", "ramp", "queue", "stop_and_go", "jam")
MAX_DROP = 0.9  # never push speed below 10% of its value


def is_peak(ts: pd.DatetimeIndex) -> np.ndarray:
    hour = ts.hour + ts.minute / 60
    in_peak = np.zeros(len(ts), dtype=bool)
    for lo, hi in PEAK_HOURS:
        in_peak |= (hour >= lo) & (hour < hi)
    return in_peak & (ts.dayofweek < 5)


def drop_fractions(
    shape: str,
    speeds: np.ndarray,
    n_steps: int,
    severity: float,
    recovery_steps: int,
    free_flow: float,
) -> np.ndarray:
    """Fraction of speed removed at each affected step (incident steps, then recovery).

    `speeds` are the original values over the whole affected span; only `jam` uses them.
    """
    i = np.arange(n_steps)
    if shape == "step":
        d = np.full(n_steps, severity)
    elif shape == "ramp":
        d = severity * np.minimum(1.0, (i + 1) / 3)
    elif shape == "queue":
        d = severity * (1 / 3 + (2 / 3) * i / max(n_steps - 1, 1))
    elif shape == "stop_and_go":
        d = severity * np.where(i % 2 == 0, 1.0, 0.5)
    elif shape == "jam":
        jam_speed = (1 - severity) * free_flow
        d = np.maximum(1 - jam_speed / speeds[:n_steps], severity / 2)
    else:
        raise ValueError(f"unknown shape {shape!r}; expected one of {SHAPES}")
    recovery = d[-1] * (1 - (np.arange(recovery_steps) + 1) / (recovery_steps + 1))
    return np.minimum(np.concatenate([d, recovery]), MAX_DROP)


def _balanced(values: list, n: int, offset: int, rng: np.random.Generator) -> list:
    """n draws where every value appears equally often (+-1), in shuffled order.

    `offset` is the running count over earlier stations, so when n does not divide
    evenly the spare draws rotate through the values and the totals stay balanced.
    """
    vals = np.asarray(values, dtype=object)
    return list(rng.permutation(vals[(offset + np.arange(n)) % len(vals)]))


def inject(
    long: pd.DataFrame, cfg: dict, seed: int, start: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (modified copy of `long` with an `injected` column, labels frame)."""
    rng = np.random.default_rng(seed)
    out = long.sort_values(["station", "ts"]).reset_index(drop=True)
    speed = out["speed"].to_numpy(dtype=float).copy()
    injected = np.zeros(len(out), dtype=bool)
    imputed = out["imputed"].to_numpy(bool) if "imputed" in out else np.zeros(len(out), bool)
    labels = []
    t0 = pd.Timestamp(start)
    min_gap = pd.Timedelta(hours=cfg["min_gap_hours"])
    per_week = cfg["per_station_week"]
    n_peak = int(round(per_week * cfg["peak_fraction"]))

    offset = 0
    for station, rows in out.groupby("station").indices.items():
        ts = pd.DatetimeIndex(out["ts"].to_numpy()[rows])
        usable = ~np.isnan(speed[rows]) & ~imputed[rows]
        free_flow = float(np.nanpercentile(speed[rows], 85))
        peak = is_peak(ts)
        week = (ts - t0) // pd.Timedelta(weeks=1)
        weeks = np.unique(week)
        n_total = len(weeks) * per_week
        severities = _balanced(cfg["severities"], n_total, offset, rng)
        durations = _balanced(cfg["durations_min"], n_total, offset, rng)
        shapes = _balanced(cfg["shapes"], n_total, offset, rng)
        offset += n_total
        n = len(rows)
        bad_before = np.concatenate([[0], np.cumsum(~usable)])  # unusable steps in [0, i)
        blocked = np.zeros(n, dtype=bool)  # starts within min_gap of a chosen incident
        k = 0
        for w in weeks:
            for want_peak in [True] * n_peak + [False] * (per_week - n_peak):
                sev, dur, shape = float(severities[k]), int(durations[k]), str(shapes[k])
                k += 1
                n_steps = dur // STEP_MINUTES
                span = n_steps + cfg["recovery_steps"]
                starts = np.arange(n - span + 1)
                ok = (
                    (week[starts] == w)
                    & (week[starts + span - 1] == w)
                    & (peak[starts] == want_peak)
                    & (bad_before[starts + span] == bad_before[starts])
                    & ~blocked[starts]
                )
                cand = starts[ok]
                if len(cand) == 0:
                    continue
                i = int(rng.choice(cand))
                lo = ts.searchsorted(ts[i] - min_gap, side="right")
                hi = ts.searchsorted(ts[i] + min_gap, side="left")
                blocked[lo:hi] = True
                idx = rows[i : i + span]
                d = drop_fractions(
                    shape, speed[idx], n_steps, sev, cfg["recovery_steps"], free_flow
                )
                speed[idx] *= 1 - d
                injected[idx] = True
                labels.append({
                    "station": station, "onset": ts[i],
                    "end": ts[i] + pd.Timedelta(minutes=dur), "severity": sev,
                    "shape": shape, "peak": want_peak,
                })  # fmt: skip
    out["speed"] = speed
    out["injected"] = injected
    labels_df = pd.DataFrame(labels, columns=LABEL_COLUMNS).sort_values(["station", "onset"])
    return out, labels_df.reset_index(drop=True)

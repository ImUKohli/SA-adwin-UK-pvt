"""G4 and G5: detector memory as the stream grows, and records processed per second.

    python -m sa_adwin.eval.profile --settings configs/tuned.yaml

The stream is one station's validation week replayed 1x, 2x and 4x, each copy shifted by a
whole week so the weekly clock stays aligned. Memory is what the detector still holds after
the stream (Python allocations seen by tracemalloc), not the peak while running.
"""

from __future__ import annotations

import argparse
import gc
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from sa_adwin.contracts import Record
from sa_adwin.data.stream import replay
from sa_adwin.detectors import METHODS

LENGTHS = (1, 2, 4)


def repeat_weeks(records: list[Record], times: int) -> list[Record]:
    week = pd.Timedelta(weeks=1)
    return [replace(r, ts=r.ts + k * week) for k in range(times) for r in records]


def held_bytes(make, records: list[Record]) -> int:
    """Bytes the detector still holds after seeing every record."""
    gc.collect()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    det = make()
    for rec in records:
        det.update(rec)
    gc.collect()
    held = tracemalloc.get_traced_memory()[0] - base
    tracemalloc.stop()
    del det
    return held


def records_per_second(make, records: list[Record], repeats: int = 3) -> float:
    """Best of `repeats` single-core runs, detector construction excluded."""
    best = float("inf")
    for _ in range(repeats):
        det = make()
        start = time.perf_counter()
        for rec in records:
            det.update(rec)
        best = min(best, time.perf_counter() - start)
    return len(records) / best


def profile(
    cal: pd.DataFrame,
    stream: pd.DataFrame,
    settings: dict,
    points: dict[str, float],
    knobs: dict[str, dict],
) -> pd.DataFrame:
    """One row per method: memory held at each stream length and throughput."""
    week = list(replay(stream))
    rows = []
    for method, setting in settings.items():
        (param,) = knobs[method]

        def make(m=method, s=setting, p=param):
            return METHODS[m](cal, **s, **{p: points[m]})

        row = {"method": method, param: points[method]}
        held_bytes(make, week)  # warm-up: one-time allocations (caches, imports) not counted
        for n in LENGTHS:
            row[f"kb_{n}x"] = held_bytes(make, repeat_weeks(week, n)) / 1024
        row["growth_4x_vs_1x"] = row[f"kb_{LENGTHS[-1]}x"] / row["kb_1x"]
        row["records_per_s"] = records_per_second(make, week)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--settings", default="configs/tuned.yaml")
    ap.add_argument("--station", default=None, help="default: first station")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tuned = yaml.safe_load(Path(args.settings).read_text(encoding="utf-8"))
    proc = Path(cfg["data"]["processed_dir"])
    seed = cfg["inject"]["seeds_validation"][0]
    cal = pd.read_parquet(proc / "calibration.parquet")
    stream = pd.read_parquet(proc / f"validation_seed{seed}.parquet")
    for df in (cal, stream):
        df["station"] = df["station"].astype(str)
    station = args.station or sorted(stream["station"].unique())[0]
    points = {m: p["matched_recall"] for m, p in tuned["points"].items()}
    table = profile(
        cal[(cal["station"] == station) & ~cal["imputed"]],
        stream[stream["station"] == station],
        tuned["settings"],
        points,
        cfg["experiment"]["knobs"],
    )
    out = Path(cfg["experiment"]["out_dir"]) / "profile.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    n_week = int((stream["station"] == station).sum())
    print(f"station {station}, validation seed {seed}, {n_week} records per week")
    print(table.round(2).to_string(index=False))
    print("saved", out)


if __name__ == "__main__":
    main()

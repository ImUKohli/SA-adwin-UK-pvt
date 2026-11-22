"""S8: run every method over its sensitivity sweep and score it (S5 -> S6 -> S7).

    python scripts/run_experiment.py --config configs/base.yaml               # validation
    python scripts/run_experiment.py --config configs/base.yaml --stations 1  # Gate 1

Writes metrics.csv (pooled), per_station.csv and incidents.csv under experiment.out_dir.
"""

from __future__ import annotations

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import yaml

from sa_adwin.data.split import split
from sa_adwin.data.stream import replay, run_stream
from sa_adwin.detectors import METHODS
from sa_adwin.eval.evaluate import match, score, station_days
from sa_adwin.eval.postprocess import to_alerts


def build(method: str, cal: pd.DataFrame, exp: dict, knob: dict):
    """A fresh detector for one station at one operating point."""
    kw = dict(knob)
    if method in ("hw_threshold", "sa_adwin"):
        kw |= exp["hw"]
    if method == "adwin_vanilla":
        kw |= exp["adwin"]
    if method == "sa_adwin":
        kw["adwin"] = exp["adwin"]
    return METHODS[method](cal, **kw)


def run_station(job: tuple, exp: dict) -> list[tuple]:
    """Every (method, knob) on one station. `warm` is clean data replayed before scoring."""
    cal, warm, stream, labels = job
    days = station_days(stream)
    out = []
    for method, sweep in exp["sweep"].items():
        ((param, values),) = sweep.items()
        for value in values:
            det = build(method, cal, exp, {param: value})
            run_stream(replay(warm), lambda _, d=det: d, method)
            signals = run_stream(replay(stream), lambda _, d=det: d, method)
            alerts = to_alerts(signals, exp["cooldown_min"])
            inc, alerts = match(alerts, labels, exp["grace_min"])
            out.append(((method, param, value), inc, alerts, days))
    return out


def summarise(results: list[tuple]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(pooled metrics, per-station metrics, per-incident rows) for one seed."""
    pooled, per_station, incidents = [], [], []
    for key in dict.fromkeys(r[0] for r in results):
        rows = [r for r in results if r[0] == key]
        tag = dict(zip(("method", "param", "value"), key, strict=True))
        for _, inc, alerts, (days, peak_days) in rows:
            station = inc["station"].iloc[0]
            per_station.append(tag | {"station": station} | score(inc, alerts, days, peak_days))
        inc_all = pd.concat([r[1] for r in rows], ignore_index=True)
        al_all = pd.concat([r[2] for r in rows if len(r[2])] or [rows[0][2]], ignore_index=True)
        days, peak_days = (sum(r[3][i] for r in rows) for i in (0, 1))
        pooled.append(tag | score(inc_all, al_all, days, peak_days))
        incidents.append(inc_all.assign(**tag))
    return pd.DataFrame(pooled), pd.DataFrame(per_station), pd.concat(incidents, ignore_index=True)


def load_jobs(cfg: dict, split_name: str, seed: int, n_stations: int | None) -> list[tuple]:
    """(calibration, clean warm-up, injected stream, labels) per station.

    Warm-up is the clean data between calibration and the scored split: nothing for
    validation, week 3 for test.
    """
    proc = Path(cfg["data"]["processed_dir"])
    cal = pd.read_parquet(proc / "calibration.parquet")
    stream = pd.read_parquet(proc / f"{split_name}_seed{seed}.parquet")
    labels = pd.read_csv(proc / f"labels_{split_name}_seed{seed}.csv", parse_dates=["onset", "end"])
    for df in (cal, stream, labels):
        df["station"] = df["station"].astype(str)
    jobs = []
    for s in sorted(stream["station"].unique())[:n_stations]:
        warm = cal.iloc[:0]
        if split_name == "test":
            clean = pd.read_parquet(proc / "stations" / f"{s}.parquet")
            warm = split(clean, cfg["data"]["start"], cfg["split"])["validation"]
        jobs.append((
            cal[(cal["station"] == s) & ~cal["imputed"]], warm,
            stream[stream["station"] == s], labels[labels["station"] == s],
        ))  # fmt: skip
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--stations", type=int, default=None, help="first N stations (default all)")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    exp = cfg["experiment"]

    tables: list[list[pd.DataFrame]] = [[], [], []]
    with Pool() as pool:
        for seed in cfg["inject"][f"seeds_{args.split}"]:
            jobs = load_jobs(cfg, args.split, seed, args.stations)
            results = [r for rs in pool.map(partial(run_station, exp=exp), jobs) for r in rs]
            for bucket, df in zip(tables, summarise(results), strict=True):
                bucket.append(df.assign(seed=seed))

    name = args.split + (f"_{args.stations}st" if args.stations else "")
    out = Path(exp["out_dir"]) / name
    out.mkdir(parents=True, exist_ok=True)
    for fname, dfs in zip(("metrics", "per_station", "incidents"), tables, strict=True):
        pd.concat(dfs, ignore_index=True).to_csv(out / f"{fname}.csv", index=False)
    cols = ["recall", "precision", "fa_per_station_day", "latency_median"]
    table = pd.concat(tables[0]).groupby(["method", "value"], sort=False)[cols].mean()
    print(table.round(3).to_string())  # mean over seeds
    print("saved", out)


if __name__ == "__main__":
    main()

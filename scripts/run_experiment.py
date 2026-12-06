"""S8: run the methods over their sensitivity sweep and score them (S5 -> S6 -> S7).

python scripts/run_experiment.py                  # validation sweep
python scripts/run_experiment.py --stations 1     # quick run (Gate 1)
python scripts/run_experiment.py --tune           # writes configs/tuned.yaml (F12)
python scripts/run_experiment.py --ablate --settings configs/tuned.yaml   # one change at a time
python scripts/run_experiment.py --split test --settings configs/tuned.yaml

Tuning can be stopped at any time; the same command resumes from its save points.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from functools import partial
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import yaml

from sa_adwin.data.split import split
from sa_adwin.data.stream import replay, run_stream
from sa_adwin.detectors import METHODS
from sa_adwin.eval import select
from sa_adwin.eval.evaluate import breakdown, match, score, station_days
from sa_adwin.eval.postprocess import to_alerts

KEY = ["method", "setting", "param", "value"]


def make_plan(knobs: dict, settings: dict[str, list[dict]]) -> list[tuple]:
    """(method, setting id, setting, knob name, knob value) for every point to run."""
    plan = []
    for method, options in settings.items():
        ((param, values),) = knobs[method].items()
        plan += [(method, i, s, param, v) for i, s in enumerate(options) for v in values]
    return plan


def run_station(job: tuple, plan: list[tuple], exp: dict, keep: bool = True) -> list[tuple]:
    """Every planned point on one station: (tag, scores, incidents or None)."""
    seed, cal, warm, stream, labels = job
    days, peak_days = station_days(stream)
    station = stream["station"].iloc[0]
    warm, stream = list(replay(warm)), list(replay(stream))  # once, shared by every point
    out = []
    for method, i, setting, param, value in plan:
        det = METHODS[method](cal, **setting, **{param: value})
        run_stream(warm, lambda _, d=det: d, method)
        signals = run_stream(stream, lambda _, d=det: d, method)
        inc, alerts = match(to_alerts(signals, exp["cooldown_min"]), labels, exp["grace_min"])
        tag = dict(zip(KEY, (method, i, param, value), strict=True)) | {"seed": seed}
        row = {"station": station, "days": days} | score(inc, alerts, days, peak_days)
        out.append((tag, row, inc.assign(**tag) if keep else None))
    return out


def load_jobs(cfg: dict, split_name: str, seed: int, n_stations: int | None) -> list[tuple]:
    """(seed, calibration, clean warm-up, injected stream, labels) per station.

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
            seed, cal[(cal["station"] == s) & ~cal["imputed"]], warm,
            stream[stream["station"] == s], labels[labels["station"] == s],
        ))  # fmt: skip
    return jobs


def run(pool: Pool, jobs: list[tuple], plan: list[tuple], exp: dict, keep: bool = True):
    """(per-station metrics, per-incident rows or None) for all jobs."""
    results = pool.map(partial(run_station, plan=plan, exp=exp, keep=keep), jobs, chunksize=1)
    rows = [r for rs in results for r in rs]
    per_station = pd.DataFrame([tag | row for tag, row, _ in rows])
    incidents = pd.concat([i for *_, i in rows], ignore_index=True) if keep else None
    return per_station, incidents


def fingerprint(cfg: dict, jobs: list[tuple]) -> str:
    """Changes with the config, the code or the data, so stale save points are never reused."""
    h = hashlib.sha256(json.dumps([cfg["experiment"], cfg["tuning"]], sort_keys=True).encode())
    root = Path(__file__).resolve().parents[1]
    for path in sorted([*(root / "src").rglob("*.py"), Path(__file__).resolve()]):
        h.update(path.read_bytes())
    for seed, *frames in jobs:
        h.update(str(seed).encode())
        for df in frames:
            h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def run_saved(pool: Pool, jobs: list[tuple], plan: list[tuple], exp: dict, name: str, save: Path):
    """Per-station metrics, one save point per seed. Finished seeds are read, not rerun."""
    parts = []
    for seed in sorted({j[0] for j in jobs}):
        path = save / f"{name}_seed{seed}.parquet"
        if not path.exists():
            start = time.perf_counter()
            per, _ = run(pool, [j for j in jobs if j[0] == seed], plan, exp, keep=False)
            tmp = path.with_suffix(".tmp")
            per.to_parquet(tmp, index=False)
            os.replace(tmp, path)  # atomic: a save point is complete or absent
            print(f"{name} seed {seed}: {time.perf_counter() - start:.0f} s", flush=True)
        else:
            print(f"{name} seed {seed}: from save point", flush=True)
        parts.append(pd.read_parquet(path))
    return pd.concat(parts, ignore_index=True)


def tune(
    pool: Pool, jobs: list[tuple], exp: dict, rule: dict, save: Path
) -> tuple[dict, pd.DataFrame]:
    """Apply the selection rule (F12). Returns (contents of tuned.yaml, all pooled points)."""
    save.mkdir(parents=True, exist_ok=True)

    def grid(method: str) -> list[dict]:
        names, values = zip(*rule["grid"][method].items(), strict=True)
        return [
            exp["settings"][method] | dict(zip(names, v, strict=True)) for v in product(*values)
        ]

    settings, curves, aucs, tables = {}, {}, {}, []
    order = ("zscore", "hw_threshold", "adwin_vanilla", "sa_adwin", "sa_adwin_fast")
    for method in [m for m in order if m in rule["grid"]]:
        options = grid(method)
        if method == "sa_adwin":  # only the input differs from Vanilla ADWIN
            options = [o | {"adwin": settings["adwin_vanilla"]} for o in options]
        if method == "sa_adwin_fast":  # the hybrid adds one option to tuned SA-ADWIN
            options = [settings["sa_adwin"] | o for o in options]
        plan = make_plan(exp["knobs"], {method: options})
        per = run_saved(pool, jobs, plan, exp, method, save)
        points = select.pool(per, KEY)
        best, auc = select.best_setting(points, rule["fa_max"])
        settings[method], curves[method] = options[best], points[points["setting"] == best]
        aucs[method] = {"best": float(auc[best]), "median": float(auc.median())}
        tables.append(points)
        print(f"{method}: setting {best} of {len(options)} {options[best]} pAUC {auc[best]:.3f}")

    ref = select.reference_point(curves["adwin_vanilla"])
    chosen = {}
    for method, pts in curves.items():
        p, reached = (
            (ref, True) if method == "adwin_vanilla"
            else select.matched_recall_point(pts, ref["recall"])
        )  # fmt: skip
        b = select.budget_point(pts, rule["fa_budget"])
        chosen[method] = {
            "matched_recall": float(p["value"]),
            "reaches_target": bool(reached),
            "fa_budget": None if b is None else float(b["value"]),
        }
    tuned = {
        "target_recall": float(ref["recall"]), "settings": settings, "points": chosen, "pauc": aucs,
    }  # fmt: skip
    return tuned, pd.concat(tables, ignore_index=True)


def merged(base: dict, change: dict) -> dict:
    """base with change applied; nested dicts (the ADWIN settings) are merged, not replaced."""
    out = dict(base)
    for k, v in change.items():
        out[k] = merged(base.get(k, {}), v) if isinstance(v, dict) else v
    return out


def ablate(
    pool: Pool, jobs: list[tuple], exp: dict, tuned: dict, variants: list[dict], save: Path
) -> pd.DataFrame:
    """Each variant = one method's frozen setting with one declared change, over the full knob.

    Scored like tuning: partial AUC, and the fewest false alerts at the frozen target recall.
    Nothing here selects or writes settings.
    """
    save.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in variants:
        method = v["method"]
        setting = merged(tuned["settings"][method], v.get("change", {}))
        tag = hashlib.sha256(json.dumps(setting, sort_keys=True).encode()).hexdigest()[:8]
        plan = make_plan(exp["knobs"], {method: [setting]})
        pts = select.pool(run_saved(pool, jobs, plan, exp, f"{v['name']}_{tag}", save), KEY)
        p, reached = select.matched_recall_point(pts, tuned["target_recall"])
        rows.append({
            "variant": v["name"], "method": method, "change": json.dumps(v.get("change", {})),
            "pauc": select.partial_auc(pts["fa_per_station_day"], pts["recall"], exp["fa_max"]),
            "knob": p["value"], "recall": p["recall"], "recall_balanced": p["recall_balanced"],
            "fa_per_station_day": p["fa_per_station_day"], "reaches_target": reached,
        })  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--stations", type=int, default=None, help="first N stations (default all)")
    ap.add_argument("--settings", default=None, help="tuned settings file, required for test")
    ap.add_argument("--tune", action="store_true", help="select settings on validation")
    ap.add_argument("--ablate", action="store_true", help="one-change variants, validation")
    args = ap.parse_args()
    if args.split == "test" and (args.tune or args.ablate or not args.settings):
        ap.error("test runs need frozen --settings and cannot be tuned or ablated on")
    if args.ablate and (args.tune or not args.settings):
        ap.error("--ablate needs frozen --settings and cannot be combined with --tune")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    exp = cfg["experiment"]
    mode = "tuning" if args.tune else "ablation" if args.ablate else args.split
    out = Path(exp["out_dir"]) / mode
    if args.stations:
        out = out.with_name(f"{out.name}_{args.stations}st")
    out.mkdir(parents=True, exist_ok=True)

    seeds = cfg["inject"][f"seeds_{args.split}"]
    jobs = [j for s in seeds for j in load_jobs(cfg, args.split, s, args.stations)]
    with Pool() as workers:
        if args.tune:
            save = out / "save_points" / fingerprint(cfg, jobs)
            tuned, points = tune(workers, jobs, exp, cfg["tuning"], save)
            points.to_csv(out / "points.csv", index=False)
            default = Path(cfg["tuning"].get("output", "configs/tuned.yaml"))
            target = out / "tuned.yaml" if args.stations else default
            target.write_text(yaml.safe_dump(tuned, sort_keys=False), encoding="utf-8")
            print(yaml.safe_dump(tuned, sort_keys=False), "\nsaved", target)
            return
        if args.ablate:
            tuned = yaml.safe_load(Path(args.settings).read_text(encoding="utf-8"))
            exp_ab = exp | {"fa_max": cfg["tuning"]["fa_max"]}
            table = ablate(workers, jobs, exp_ab, tuned, cfg["ablations"], out / "save_points")
            table.to_csv(out / "ablation.csv", index=False)
            print(f"target recall {tuned['target_recall']:.3f}")
            print(table.drop(columns="change").round(3).to_string(index=False))
            print("saved", out)
            return
        settings, tuned = exp["settings"], None
        if args.settings:
            tuned = yaml.safe_load(Path(args.settings).read_text(encoding="utf-8"))
            settings = tuned["settings"]
        plan = make_plan(exp["knobs"], {m: [s] for m, s in settings.items()})
        per_station, incidents = run(workers, jobs, plan, exp)

    metrics = select.pool(per_station, KEY)
    latency = incidents.groupby(KEY)["latency_min"].median().rename("latency_median")
    metrics = metrics.merge(latency.reset_index(), on=KEY)
    for name, df in [("metrics", metrics), ("per_station", per_station), ("incidents", incidents)]:
        df.to_csv(out / f"{name}.csv", index=False)
    cols = ["recall", "recall_balanced", "precision", "fa_per_station_day", "latency_median"]
    print(metrics.set_index(["method", "value"])[cols].round(3).to_string())
    if tuned:  # recall by incident type at each method's frozen operating point
        for kind in ("matched_recall", "fa_budget"):
            points = {m: p[kind] for m, p in tuned["points"].items() if p[kind] is not None}
            table = breakdown(incidents, points)
            table.to_csv(out / f"breakdown_{kind}.csv")
            print()
            print(f"At the {kind} points {points}:")
            print(table.round(3).to_string())
    print("saved", out)


if __name__ == "__main__":
    main()

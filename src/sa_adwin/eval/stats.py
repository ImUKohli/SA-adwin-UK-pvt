"""Confidence intervals and paired tests at the frozen operating points (E14).

    python -m sa_adwin.eval.stats --split test --settings configs/tuned.yaml

The unit is the sensor: counts are summed over the 5 seeds per sensor first, because seeds
reuse the same traffic. Paired Wilcoxon signed-rank tests over sensors (planned in the
research log, section 5), and 95% intervals from resampling sensors with replacement
(10,000 resamples, fixed seed). Secondary comparisons are Holm-corrected.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

# Declared before running (E14): the hypothesis test, then the secondary comparisons.
PRIMARY = [("sa_adwin", "adwin_vanilla")]
SECONDARY = [
    ("sa_adwin", "hw_threshold"),
    ("sa_adwin", "zscore"),
    ("sa_adwin_fast", "adwin_vanilla"),
    ("sa_adwin_fast", "sa_adwin"),
    ("hw_threshold", "zscore"),
]
METRICS = ("recall", "fa_per_station_day")
COUNTS = ["incidents", "detected", "alerts", "false_alerts", "days"]


def per_sensor(per_station: pd.DataFrame, points: dict[str, float]) -> pd.DataFrame:
    """Counts at each method's operating point, summed over seeds: one row per (method, sensor)."""
    rows = [
        per_station[(per_station["method"] == m) & np.isclose(per_station["value"], v)]
        for m, v in points.items()
    ]
    return pd.concat(rows).groupby(["method", "station"])[COUNTS].sum().reset_index()


def rates(c: pd.DataFrame) -> dict[str, float]:
    """Pooled rates from summed counts."""
    return {
        "recall": c["detected"].sum() / c["incidents"].sum(),
        "fa_per_station_day": c["false_alerts"].sum() / c["days"].sum(),
        "precision": 1 - c["false_alerts"].sum() / max(c["alerts"].sum(), 1),
    }


def bootstrap(counts: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> np.ndarray:
    """Resampled sensor indices, shared by every method so differences stay paired."""
    sensors = np.sort(counts["station"].unique())
    rng = np.random.default_rng(seed)
    return sensors[rng.integers(0, len(sensors), size=(n_boot, len(sensors)))]


def _resampled(counts: pd.DataFrame, method: str, draws: np.ndarray) -> dict[str, np.ndarray]:
    c = counts[counts["method"] == method].set_index("station")
    out = {}
    for metric, (num, den) in {
        "recall": ("detected", "incidents"),
        "fa_per_station_day": ("false_alerts", "days"),
    }.items():
        n, d = c[num].reindex(draws.ravel()).to_numpy(), c[den].reindex(draws.ravel()).to_numpy()
        out[metric] = n.reshape(draws.shape).sum(1) / d.reshape(draws.shape).sum(1)
    return out


def summarise(counts: pd.DataFrame, draws: np.ndarray) -> pd.DataFrame:
    """Pooled rate and 95% interval per method."""
    rows = []
    for method in counts["method"].unique():
        point = rates(counts[counts["method"] == method])
        boot = _resampled(counts, method, draws)
        row = {"method": method, "precision": point["precision"]}
        for metric in METRICS:
            lo, hi = np.percentile(boot[metric], [2.5, 97.5])
            row |= {metric: point[metric], f"{metric}_lo": lo, f"{metric}_hi": hi}
        rows.append(row)
    return pd.DataFrame(rows)


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return list(adj)


def compare(counts: pd.DataFrame, draws: np.ndarray, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """For each pair and metric: pooled difference a - b, 95% interval, Wilcoxon p over sensors."""
    rows = []
    for a, b in pairs:
        ca = counts[counts["method"] == a].set_index("station")
        cb = counts[counts["method"] == b].set_index("station").reindex(ca.index)
        ba, bb = _resampled(counts, a, draws), _resampled(counts, b, draws)
        for metric, (num, den) in {
            "recall": ("detected", "incidents"),
            "fa_per_station_day": ("false_alerts", "days"),
        }.items():
            diff = rates(ca.reset_index())[metric] - rates(cb.reset_index())[metric]
            lo, hi = np.percentile(ba[metric] - bb[metric], [2.5, 97.5])
            per_a, per_b = ca[num] / ca[den], cb[num] / cb[den]
            d = (per_a - per_b).to_numpy()
            p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, zero_method="wilcox").pvalue)
            rows.append({
                "a": a, "b": b, "metric": metric, "diff": diff, "lo": lo, "hi": hi,
                "sensors_a_better": int((d > 0).sum() if metric == "recall" else (d < 0).sum()),
                "sensors": len(d), "p": p,
            })  # fmt: skip
    return pd.DataFrame(rows)


def analyse(
    counts: pd.DataFrame, pairs: list[tuple[str, str]] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Intervals per method and the declared comparisons, Holm over the secondary ones."""
    draws = bootstrap(counts)
    table = summarise(counts, draws)
    pairs = [p for p in (pairs or PRIMARY + SECONDARY) if set(p) <= set(counts["method"])]
    tests = compare(counts, draws, pairs)
    is_primary = tests[["a", "b"]].apply(tuple, axis=1).isin(PRIMARY)
    tests["p_holm"] = tests["p"]
    tests.loc[~is_primary, "p_holm"] = holm(list(tests.loc[~is_primary, "p"]))
    tests["role"] = np.where(is_primary, "primary", "secondary")
    return table, tests


def by_group(
    counts: pd.DataFrame, groups: pd.Series, pairs: list[tuple[str, str]] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """analyse() within each sensor group (e.g. congested vs quiet); groups maps station -> label.

    Each group is resampled and corrected on its own; sensors without a label are left out.
    """
    tables, tests = [], []
    labelled = counts.assign(group=counts["station"].map(groups)).dropna(subset=["group"])
    for label, part in labelled.groupby("group"):
        t, s = analyse(part.drop(columns="group"), pairs)
        n = part["station"].nunique()
        tables.append(t.assign(group=label, sensors_in_group=n))
        tests.append(s.assign(group=label))
    return pd.concat(tables, ignore_index=True), pd.concat(tests, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--settings", default="configs/tuned.yaml")
    ap.add_argument("--groups", default=None, help="CSV with a station column, e.g. sensor_types")
    ap.add_argument("--group-col", default="congested", help="column in --groups to split by")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tuned = yaml.safe_load(Path(args.settings).read_text(encoding="utf-8"))
    run_dir = Path(cfg["experiment"]["out_dir"]) / args.split
    per_station = pd.read_csv(run_dir / "per_station.csv", dtype={"station": str})
    points = {m: p["matched_recall"] for m, p in tuned["points"].items()}
    counts = per_sensor(per_station, points)
    pd.set_option("display.width", 200)

    if args.groups:
        g = pd.read_csv(args.groups, dtype={"station": str}).set_index("station")[args.group_col]
        table, tests = by_group(counts, g)
        stem = f"stats_by_{args.group_col}"
        table.to_csv(run_dir / f"{stem}_methods.csv", index=False)
        tests.to_csv(run_dir / f"{stem}_tests.csv", index=False)
        print(f"{args.split}: split by {args.group_col}, seeds summed per sensor")
    else:
        table, tests = analyse(counts)
        table.to_csv(run_dir / "stats_methods.csv", index=False)
        tests.to_csv(run_dir / "stats_tests.csv", index=False)
        print(f"{args.split}: {counts['station'].nunique()} sensors, seeds summed per sensor")
    print(table.round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    print("saved", run_dir)


if __name__ == "__main__":
    main()

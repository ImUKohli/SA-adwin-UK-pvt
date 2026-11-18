"""Figures. Run as a module so no extra scripts are needed:

    python -m sa_adwin.plots injections --config configs/base.yaml

Incidents are picked with the seed in `figures.seed`, so the same figure is
produced on every run and on every teammate's machine.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

CONTEXT = pd.Timedelta(hours=2)


def pick_incidents(labels: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """n incidents, half peak and half off-peak where possible, chosen reproducibly."""
    rng = np.random.default_rng(seed)
    n_peak = min(n // 2, int(labels["peak"].sum()))
    parts = [
        labels[labels["peak"] == flag].iloc[
            rng.choice(int((labels["peak"] == flag).sum()), size=k, replace=False)
        ]
        for flag, k in [(True, n_peak), (False, min(n - n_peak, int((~labels["peak"]).sum())))]
    ]
    return pd.concat(parts).sort_values(["station", "onset"]).reset_index(drop=True)


def plot_injections(
    original: pd.DataFrame, injected: pd.DataFrame, picked: pd.DataFrame, ncols: int = 5
) -> plt.Figure:
    """One panel per incident: original vs injected speed, incident window shaded."""
    nrows = int(np.ceil(len(picked) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), squeeze=False)
    for ax, inc in zip(axes.flat, picked.itertuples(), strict=False):
        lo, hi = inc.onset - CONTEXT, inc.end + CONTEXT
        for df, label, kw in [
            (original, "original", {"lw": 2.0, "alpha": 0.45, "color": "tab:gray"}),
            (injected, "injected", {"lw": 1.2, "color": "tab:blue"}),
        ]:
            s = df[(df["station"] == inc.station) & df["ts"].between(lo, hi)]
            ax.plot(s["ts"], s["speed"], label=label, **kw)
        ax.axvspan(inc.onset, inc.end, color="tab:red", alpha=0.12)
        ax.set_title(
            f"{inc.station} · {inc.severity:.0%} · {inc.onset_type} · "
            f"{'peak' if inc.peak else 'off-peak'}\n{inc.onset:%a %b %d %H:%M}",
            fontsize=8,
        )
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
        ax.set_ylabel("mph", fontsize=7)
    for ax in axes.flat[len(picked) :]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def _injections(cfg: dict) -> Path:
    d, f = cfg["data"], cfg["figures"]
    proc = Path(d["processed_dir"])
    seed = cfg["inject"]["seeds_validation"][0]
    labels = pd.read_csv(proc / f"labels_validation_seed{seed}.csv", parse_dates=["onset", "end"])
    labels["station"] = labels["station"].astype(str)
    injected = pd.read_parquet(proc / f"validation_seed{seed}.parquet")
    picked = pick_incidents(labels, f["n_injections"], f["seed"])
    original = pd.concat(
        pd.read_parquet(proc / "stations" / f"{s}.parquet") for s in picked["station"].unique()
    )
    for df in (original, injected):
        df["station"] = df["station"].astype(str)
    out = Path(f["out_dir"]) / f"injections_validation_seed{seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_injections(original, injected, picked).savefig(out, dpi=150)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("figure", choices=["injections"])
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    print("saved", {"injections": _injections}[args.figure](cfg))


if __name__ == "__main__":
    main()

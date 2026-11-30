"""Choosing settings and operating points on validation, by a rule fixed in advance (F12)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def pool(per_station: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Pooled metrics from per-station counts (summed over stations and seeds)."""
    cols = ["incidents", "detected", "alerts", "false_alerts", "days"]
    g = per_station.groupby(by, sort=False)[cols].sum().reset_index()
    g["recall"] = g["detected"] / g["incidents"]
    split = ["incidents_abrupt", "detected_abrupt"]
    if set(split) <= set(per_station.columns):  # F13: abrupt and gradual weighted equally
        n = per_station.groupby(by, sort=False)[split].sum().reset_index(drop=True)
        gradual = (g["detected"] - n["detected_abrupt"]) / (g["incidents"] - n["incidents_abrupt"])
        g["recall_balanced"] = (n["detected_abrupt"] / n["incidents_abrupt"] + gradual) / 2
    g["precision"] = (g["alerts"] - g["false_alerts"]) / g["alerts"].where(g["alerts"] > 0)
    g["fa_per_station_day"] = g["false_alerts"] / g["days"]
    pr = g["precision"].fillna(0) + g["recall"]
    g["f1"] = (2 * g["precision"].fillna(0) * g["recall"] / pr.where(pr > 0)).fillna(0)
    return g


def partial_auc(fa: np.ndarray, recall: np.ndarray, fa_max: float) -> float:
    """Mean over false-alert budgets in [0, fa_max] of the best recall within that budget."""
    order = np.argsort(fa, kind="stable")
    fa, best = np.asarray(fa)[order], np.maximum.accumulate(np.asarray(recall)[order])
    keep = fa < fa_max
    fa, best = fa[keep], best[keep]
    if len(fa) == 0:
        return 0.0
    return float((np.diff(np.append(fa, fa_max)) * best).sum() / fa_max)


def best_setting(points: pd.DataFrame, fa_max: float) -> tuple[int, pd.Series]:
    """(winning setting id, partial AUC of every setting). Ties go to the lowest id."""
    auc = points.groupby("setting").apply(
        lambda g: partial_auc(g["fa_per_station_day"], g["recall"], fa_max), include_groups=False
    )
    return int(auc.idxmax()), auc


def reference_point(points: pd.DataFrame) -> pd.Series:
    """Highest F1, then fewest false alerts."""
    return points.sort_values(["f1", "fa_per_station_day"], ascending=[False, True]).iloc[0]


def matched_recall_point(points: pd.DataFrame, target: float) -> tuple[pd.Series, bool]:
    """(fewest false alerts with recall >= target, True), or (highest recall, False)."""
    ok = points[points["recall"] >= target - 1e-12]
    if len(ok):
        return ok.sort_values(["fa_per_station_day", "recall"], ascending=[True, False]).iloc[
            0
        ], True
    return points.sort_values(["recall", "fa_per_station_day"], ascending=[False, True]).iloc[
        0
    ], False


def budget_point(points: pd.DataFrame, fa_budget: float) -> pd.Series | None:
    """Highest recall with at most fa_budget false alerts per station-day."""
    ok = points[points["fa_per_station_day"] <= fa_budget]
    if ok.empty:
        return None
    return ok.sort_values(["recall", "fa_per_station_day"], ascending=[False, True]).iloc[0]

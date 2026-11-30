import numpy as np
import pandas as pd
import pytest

from sa_adwin.eval.select import (
    best_setting,
    budget_point,
    matched_recall_point,
    partial_auc,
    pool,
    reference_point,
)

POINTS = pd.DataFrame(
    {
        "setting": [0, 0, 0, 1, 1, 1],
        "value": [1, 2, 3, 1, 2, 3],
        "recall": [0.8, 0.6, 0.2, 0.7, 0.5, 0.4],
        "fa_per_station_day": [2.0, 0.5, 0.1, 0.6, 0.3, 0.05],
        "f1": [0.3, 0.6, 0.3, 0.5, 0.6, 0.5],
    }
)


def test_partial_auc_by_hand():
    # recall 0 up to FA 0.1, then 0.2 until 0.5, then 0.6 until 1.0
    assert partial_auc([2.0, 0.5, 0.1], [0.8, 0.6, 0.2], 1.0) == pytest.approx(0.08 + 0.30)
    assert partial_auc([2.0], [0.9], 1.0) == 0.0  # only over-budget points
    # a point that is worse on both axes cannot lower the score
    assert partial_auc([0.1, 0.2], [0.5, 0.1], 1.0) == pytest.approx(0.45)


def test_best_setting_and_points():
    setting, auc = best_setting(POINTS, 1.0)
    assert setting == 1 and auc[1] > auc[0]
    one = POINTS[POINTS.setting == 1]
    assert reference_point(POINTS)["fa_per_station_day"] == 0.3  # F1 tie: fewer false alerts
    p, reached = matched_recall_point(one, 0.5)
    assert reached and p["value"] == 2
    p, reached = matched_recall_point(one, 0.9)
    assert not reached and p["value"] == 1
    assert budget_point(one, 0.3)["value"] == 2 and budget_point(one, 0.01) is None


def test_pool_sums_counts_before_dividing():
    per = pd.DataFrame(
        {
            "k": [1, 1], "incidents": [6, 6], "detected": [6, 0], "alerts": [8, 0],
            "false_alerts": [2, 0], "days": [7.0, 7.0],
        }
    )  # fmt: skip
    r = pool(per, ["k"]).iloc[0]
    assert (r.recall, r.precision) == (0.5, 0.75)
    assert r.fa_per_station_day == pytest.approx(2 / 14) and np.isclose(r.f1, 0.6)


def test_balanced_recall_weights_abrupt_and_gradual_equally():
    per = pd.DataFrame(
        {
            "k": [1], "incidents": [10], "detected": [7], "alerts": [7], "false_alerts": [0],
            "days": [1.0], "incidents_abrupt": [6], "detected_abrupt": [6],
        }
    )  # fmt: skip
    r = pool(per, ["k"]).iloc[0]
    assert r.recall == 0.7 and r.recall_balanced == pytest.approx((1.0 + 0.25) / 2)

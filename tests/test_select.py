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


def _counts():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(30):
        for method, fa, det in (("good", 1, 9), ("bad", 6, 8)):
            rows.append({"method": method, "station": f"S{s}", "incidents": 10,
                         "detected": det - int(rng.integers(0, 2)), "alerts": 12,
                         "false_alerts": fa + int(rng.integers(0, 2)), "days": 7.0})  # fmt: skip
    return pd.DataFrame(rows)


def test_stats_intervals_tests_and_holm():
    from sa_adwin.eval.stats import bootstrap, compare, holm, per_sensor, summarise

    counts = _counts()
    draws = bootstrap(counts, n_boot=500, seed=1)
    assert (draws == bootstrap(counts, n_boot=500, seed=1)).all()  # reproducible
    s = summarise(counts, draws).set_index("method")
    for m in ("good", "bad"):
        for metric in ("recall", "fa_per_station_day"):
            assert s.loc[m, f"{metric}_lo"] <= s.loc[m, metric] <= s.loc[m, f"{metric}_hi"]
    t = compare(counts, draws, [("good", "bad")]).set_index("metric")
    assert t.loc["fa_per_station_day", "diff"] < 0 and t.loc["fa_per_station_day", "hi"] < 0
    assert t.loc["fa_per_station_day", "p"] < 0.001
    assert t.loc["fa_per_station_day", "sensors_a_better"] == 30
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    per = pd.DataFrame({"method": ["m", "m"], "value": [1.0, 2.0], "station": ["A", "A"],
                        "incidents": [5, 9], "detected": [1, 9], "alerts": [1, 1],
                        "false_alerts": [0, 0], "days": [7.0, 7.0]})  # fmt: skip
    assert per_sensor(per, {"m": 1.0})["detected"].tolist() == [1]


def test_stats_by_group_splits_sensors():
    from sa_adwin.eval.stats import by_group

    counts = _counts()
    stations = sorted(counts["station"].unique())
    groups = pd.Series({s: i < 10 for i, s in enumerate(stations)})  # 10 vs 20 sensors
    table, tests = by_group(counts, groups, [("good", "bad")])
    sizes = table.groupby("group")["sensors_in_group"].first()
    assert sizes.to_dict() == {False: 20, True: 10}
    assert set(tests["group"]) == {False, True}
    assert set(table["method"]) == set(counts["method"])

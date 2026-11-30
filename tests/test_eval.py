import numpy as np
import pandas as pd
import pytest
from fixtures import INJECT_CFG, SPLIT, START, make_long
from run_experiment import ablate, fingerprint, make_plan, merged, run, tune

from sa_adwin.contracts import LABEL_COLUMNS, Signal
from sa_adwin.data.inject import inject
from sa_adwin.data.split import split
from sa_adwin.eval.evaluate import breakdown, match, score, station_days
from sa_adwin.eval.postprocess import to_alerts

T = pd.Timestamp


def sig(ts, direction=-1, station="A"):
    return Signal(station, T(ts), "m", direction)


def test_filter_keeps_drops_and_merges_within_cooldown():
    s = [sig("2017-03-14 08:00"), sig("2017-03-14 08:05", +1), sig("2017-03-14 08:25"),
         sig("2017-03-14 08:30"), sig("2017-03-14 08:10", station="B")]  # fmt: skip
    alerts = to_alerts(s, cooldown_min=30)
    assert list(alerts[alerts.station == "A"].ts) == [T("2017-03-14 08:00"), T("2017-03-14 08:30")]
    assert list(alerts[alerts.station == "B"].ts) == [T("2017-03-14 08:10")]


def test_toy_stream_scored_by_hand():
    """3 incidents: caught at once, caught late in the grace period, missed. 3 false alerts."""
    labels = pd.DataFrame(
        [
            ("A", T("2017-03-14 08:00"), T("2017-03-14 08:30"), 0.5, "step", True),
            ("A", T("2017-03-15 12:00"), T("2017-03-15 12:15"), 0.2, "ramp", False),
            ("A", T("2017-03-16 20:00"), T("2017-03-16 20:30"), 0.35, "jam", False),
        ],
        columns=LABEL_COLUMNS,
    )
    alerts = pd.DataFrame(
        [
            ("A", T("2017-03-14 07:55")),  # just before onset: false, in the peak
            ("A", T("2017-03-14 08:10")),  # hit, 10 min
            ("A", T("2017-03-15 12:25")),  # hit inside the 15 min grace, 25 min
            ("A", T("2017-03-16 20:45")),  # exactly end + 15: window is half open, false
            ("B", T("2017-03-14 08:10")),  # other station: false, in the peak
        ],
        columns=["station", "ts"],
    )
    inc, al = match(alerts, labels)
    m = score(inc, al, days=2.0, peak_days=1.0)
    assert list(inc["detected"]) == [True, True, False]
    assert (m["recall"], m["precision"]) == (pytest.approx(2 / 3), pytest.approx(2 / 5))
    assert (m["false_alerts"], m["fa_per_station_day"], m["fa_per_station_day_peak"]) == (3, 1.5, 2)
    assert (m["latency_median"], m["latency_p90"]) == (17.5, pytest.approx(23.5))


def test_no_alerts_scores_zero_recall():
    labels = pd.DataFrame(
        [("A", T("2017-03-14 08:00"), T("2017-03-14 08:30"), 0.5, "step", True)],
        columns=LABEL_COLUMNS,
    )
    m = score(*match(to_alerts([], 30), labels), days=1.0, peak_days=1.0)
    assert m["recall"] == 0 and m["false_alerts"] == 0 and np.isnan(m["precision"])


def test_station_days_counts_readings():
    assert station_days(make_long(n_stations=2, n_weeks=1)) == (14.0, 10.0)


def test_runner_and_tuner_end_to_end(tmp_path):
    parts = split(make_long(n_stations=1), START, SPLIT)
    cal = parts["calibration"]
    stream, labels = inject(parts["validation"], INJECT_CFG, seed=1, start=START)
    job = (1, cal, cal.iloc[:0], stream, labels)
    adwin = {"min_window_length": 1, "grace_period": 1}
    exp = {
        "cooldown_min": 30, "grace_min": 15,
        "settings": {"zscore": {"window": 12}, "hw_threshold": {"m": 2016},
                     "adwin_vanilla": adwin, "sa_adwin": {"m": 2016, "adwin": adwin}},
        "knobs": {"zscore": {"threshold": [3, 6]}, "hw_threshold": {"threshold": [3, 6]},
                  "adwin_vanilla": {"delta": [0.5, 0.9]}, "sa_adwin": {"delta": [0.5, 0.9]}},
    }  # fmt: skip

    class Serial:  # stands in for multiprocessing.Pool
        def map(self, f, jobs, chunksize=1):
            return [f(j) for j in jobs]

    plan = make_plan(exp["knobs"], {m: [s] for m, s in exp["settings"].items()})
    per, inc = run(Serial(), [job], plan, exp)
    assert len(per) == 8 and len(inc) == 8 * 6 and per["recall"].between(0, 1).all()
    pd.testing.assert_frame_equal(per, run(Serial(), [job], plan, exp)[0])  # repeatable

    grid = {"zscore": {"window": [6, 12]}, "hw_threshold": {"alpha": [0.001]},
            "adwin_vanilla": {"grace_period": [5]}, "sa_adwin": {"alpha": [0.001]}}  # fmt: skip
    rule = {"grid": grid, "fa_max": 1.0, "fa_budget": 0.5}
    tuned, points = tune(Serial(), [job], exp, rule, tmp_path / "full")
    assert tuned["settings"]["sa_adwin"]["adwin"] == tuned["settings"]["adwin_vanilla"]
    assert tuned["settings"]["adwin_vanilla"]["grace_period"] == 5
    assert set(tuned["points"]) == set(exp["knobs"]) and len(points) == 2 * 5

    class Dies(Serial):  # stopped partway: one method finished, then interrupted
        calls = 0

        def map(self, f, jobs, chunksize=1):
            self.calls += 1
            if self.calls > 1:
                raise KeyboardInterrupt
            return super().map(f, jobs)

    with pytest.raises(KeyboardInterrupt):
        tune(Dies(), [job], exp, rule, tmp_path / "cut")
    assert [p.name for p in (tmp_path / "cut").iterdir()] == ["zscore_seed1.parquet"]
    resumed, resumed_points = tune(Serial(), [job], exp, rule, tmp_path / "cut")
    assert resumed == tuned
    pd.testing.assert_frame_equal(resumed_points, points)


def test_fingerprint_tracks_config_and_data():
    long = make_long(n_stations=1, n_weeks=1)
    cfg = {"experiment": {"a": 1}, "tuning": {"b": 2}}
    base = fingerprint(cfg, [(1, long)])
    assert base == fingerprint(cfg, [(1, long.copy())])
    other = long.copy()
    other.loc[0, "speed"] += 0.001
    assert base != fingerprint(cfg, [(1, other)])
    assert base != fingerprint(cfg | {"tuning": {"b": 3}}, [(1, long)])


def test_breakdown_at_operating_points():
    rows = [
        ("m", 1.0, "step", 0.2, True, True, 5.0, 15),
        ("m", 1.0, "step", 0.5, False, False, np.nan, 60),
        ("m", 1.0, "jam", 0.5, True, True, 10.0, 15),
        ("m", 2.0, "jam", 0.5, True, False, np.nan, 15),  # other knob value: ignored
    ]
    t0 = T("2017-03-14 08:00")
    cols = ["method", "value", "shape", "severity", "peak", "detected", "latency_min"]
    inc = pd.DataFrame([r[:7] for r in rows], columns=cols).assign(
        onset=t0, end=[t0 + pd.Timedelta(minutes=r[7]) for r in rows]
    )
    b = breakdown(inc, {"m": 1.0}).loc["m"]
    assert (b["step"], b["jam"], b["50%"], b["15 min"], b["60 min"]) == (0.5, 1.0, 0.5, 1.0, 0.0)
    assert (b["peak"], b["off-peak"], b["step_latency_median"]) == (1.0, 0.0, 5.0)


def test_ablation_changes_one_thing_and_matches_its_base(tmp_path):
    assert merged({"a": 1, "adwin": {"clock": 1, "q": 0}}, {"adwin": {"clock": 32}}) == {
        "a": 1, "adwin": {"clock": 32, "q": 0},
    }  # fmt: skip
    parts = split(make_long(n_stations=1), START, SPLIT)
    cal = parts["calibration"]
    stream, labels = inject(parts["validation"], INJECT_CFG, seed=1, start=START)
    job = (1, cal, cal.iloc[:0], stream, labels)

    class Serial:
        def map(self, f, jobs, chunksize=1):
            return [f(j) for j in jobs]

    exp = {"cooldown_min": 30, "grace_min": 15, "fa_max": 1.0,
           "knobs": {"hw_threshold": {"threshold": [2, 4]}}}  # fmt: skip
    base = {"m": 2016, "alpha": 0.01}
    tuned = {"target_recall": 0.5, "settings": {"hw_threshold": base}}
    variants = [
        {"name": "base", "method": "hw_threshold"},
        {"name": "no_season", "method": "hw_threshold", "change": {"m": 1}},
    ]
    t = ablate(Serial(), [job], exp, tuned, variants, tmp_path)
    assert list(t["variant"]) == ["base", "no_season"]
    direct = run(
        Serial(), [job], make_plan(exp["knobs"], {"hw_threshold": [base]}), exp, keep=False
    )[0]
    assert t.loc[0, "recall"] in set(direct["recall"])  # the base row is the frozen setting itself

import numpy as np
import pandas as pd
import pytest
from fixtures import SPLIT, START, make_long
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from sa_adwin.contracts import Record
from sa_adwin.data.split import split
from sa_adwin.data.stream import replay, run_stream
from sa_adwin.detectors import METHODS
from sa_adwin.detectors.adwin_vanilla import ScaledADWIN, Scaler01, VanillaADWIN
from sa_adwin.detectors.holt_winters import HoltWinters, SeasonalResidual, slot_of


@pytest.fixture(scope="module")
def parts():
    return split(make_long(n_stations=1), START, SPLIT)


def _with_drop(frame, start, minutes, factor=0.5):
    out, t0 = frame.copy(), pd.Timestamp(start)
    hit = (out["ts"] >= t0) & (out["ts"] < t0 + pd.Timedelta(minutes=minutes))
    out.loc[hit, "speed"] *= factor
    return out


@pytest.mark.parametrize("m", [288, 2016])
def test_holt_winters_matches_statsmodels(m):
    rng = np.random.default_rng(0)
    season = 10 * np.sin(2 * np.pi * np.arange(m) / m)
    y = 60 + np.tile(season, 2) + rng.normal(0, 1, 2 * m)
    a, b, g = 0.2, 0.05, 0.1
    fit = ExponentialSmoothing(
        y, trend="add", seasonal="add", seasonal_periods=m, initialization_method="known",
        initial_level=60.0, initial_trend=0.0, initial_seasonal=season,
    ).fit(smoothing_level=a, smoothing_trend=b, smoothing_seasonal=g, optimized=False)  # fmt: skip
    hw, ours = HoltWinters(a, b, g, 60.0, 0.0, season), []
    for t, v in enumerate(y):
        ours.append(hw.forecast(t % m))
        hw.update(v, t % m)
    np.testing.assert_allclose(ours, fit.fittedvalues, rtol=1e-8)


def test_slot_follows_the_clock():
    assert slot_of(pd.Timestamp("2017-02-27 00:00"), 2016) == 0  # Monday midnight
    assert slot_of(pd.Timestamp("2017-03-12 03:00"), 288) == 36  # unaffected by a DST gap


def test_calibration_slots_match_slot_of(parts):
    cal = parts["calibration"]
    r = SeasonalResidual(cal, m=288)
    expected = (
        cal.groupby([slot_of(t, 288) for t in cal["ts"]])["speed"].mean() - cal["speed"].mean()
    )
    np.testing.assert_allclose(r.hw.season, expected)


def test_robust_update_keeps_incident_out_of_the_model(parts):
    val = _with_drop(parts["validation"], "2017-03-14 12:00", 60)
    ts = pd.Timestamp("2017-03-14 12:55")
    out = {}
    for robust in (True, False):
        r = SeasonalResidual(parts["calibration"], alpha=0.1, robust=robust)
        out[robust] = {rec.ts: r.update(rec) for rec in replay(val)}[ts]
    assert out[True] < out[False] < 0  # drop stays more visible with the robust update


def test_scaler_clips_to_unit_interval():
    s = Scaler01(20, 70)
    assert [s(0), s(20), s(45), s(70), s(99)] == [0, 0, 0.5, 1, 1]


def test_adwin_reports_direction_of_the_shift():
    core = ScaledADWIN(Scaler01(0, 100), delta=0.002)
    shifts = [core.update(x) for x in [80.0] * 200 + [20.0] * 40 + [80.0] * 200]
    down = [s for s in shifts[200:240] if s is not None]
    up = [s for s in shifts[245:] if s is not None]
    assert down and all(s < 0 for s in down)
    assert up and all(s > 0 for s in up)


# ADWIN's default delta cannot see a one-hour event at 5-min sampling (F9), so the
# interface test uses a loose operating point for both ADWIN methods.
LOOSE = {"min_window_length": 1, "grace_period": 1}
SENSITIVE = {
    "adwin_vanilla": {"delta": 0.9, **LOOSE},
    "sa_adwin": {"delta": 0.9, "adwin": LOOSE},
}


@pytest.mark.parametrize("name", METHODS)
def test_interface_flags_a_big_drop_and_is_causal(parts, name):
    val = _with_drop(parts["validation"], "2017-03-14 12:00", 60, factor=0.3)
    cal = parts["calibration"]

    def signals(frame):
        return run_stream(
            replay(frame), lambda s: METHODS[name](cal, **SENSITIVE.get(name, {})), name
        )

    full = signals(val)
    lo, hi = pd.Timestamp("2017-03-14 12:00"), pd.Timestamp("2017-03-14 13:15")
    assert any(s.direction == -1 and lo <= s.ts < hi for s in full)
    # cutting the future off must not change anything that came before
    cut = pd.Timestamp("2017-03-14 12:30")
    assert signals(val[val["ts"] < cut]) == [s for s in full if s.ts < cut]


def test_imputed_records_never_reach_a_detector():
    class Spy:
        def __init__(self, station):
            pass

        def update(self, rec):
            assert not rec.imputed

    long = make_long(n_stations=1, n_weeks=1)
    long.loc[10:12, "imputed"] = True
    assert run_stream(replay(long), Spy, "spy") == []


def test_holt_winters_memory_is_fixed(parts):
    r = SeasonalResidual(parts["calibration"])
    size = r.hw.season.nbytes
    for rec in replay(parts["validation"]):
        r.update(rec)
    assert r.hw.season.nbytes == size
    assert isinstance(r.update(Record("S0", pd.Timestamp("2017-03-20"), 60.0)), float)


def test_profile_memory_flat_and_throughput(parts):
    from sa_adwin.eval.profile import profile, repeat_weeks

    week = list(replay(parts["validation"]))
    two = repeat_weeks(week, 2)
    assert two[len(week)].ts - two[0].ts == pd.Timedelta(weeks=1)
    assert [slot_of(r.ts, 2016) for r in two[len(week) :]] == [slot_of(r.ts, 2016) for r in week]

    settings = {"zscore": {}, "hw_threshold": {"m": 2016}}
    knobs = {"zscore": {"threshold": []}, "hw_threshold": {"threshold": []}}
    points = {"zscore": 3.0, "hw_threshold": 3.0}
    t = profile(parts["calibration"], parts["validation"], settings, points, knobs).set_index(
        "method"
    )
    assert (t["records_per_s"] > 1000).all()
    for m in ("zscore", "hw_threshold"):  # fixed-size state: no growth with stream length
        assert abs(t.loc[m, "kb_4x"] - t.loc[m, "kb_1x"]) < 2


def test_vanilla_scaling_ignores_missing_calibration_readings(parts):
    cal = parts["calibration"].copy()
    clean = VanillaADWIN(cal).core.scaler
    cal.loc[cal.index[:12], "speed"] = np.nan  # e.g. the daylight-saving hour
    gappy = VanillaADWIN(cal).core.scaler
    assert np.isfinite([gappy.lo, gappy.span]).all()
    assert (gappy.lo, gappy.span) == pytest.approx((clean.lo, clean.span), abs=1.0)


def test_hourly_spread_and_tail_clipping(parts):
    cal = parts["calibration"]
    flat = SeasonalResidual(cal)
    hourly = SeasonalResidual(cal, sd_by_hour=True)
    assert flat.sd_hour is None and hourly.sd_hour.shape == (24,)
    assert hourly.normalise(2.0, 8) == pytest.approx(2.0 / hourly.sd_hour[8])
    assert flat.normalise(2.0, 8) == 2.0
    lo0, hi0 = flat.input_bounds(0.0)
    lo5, hi5 = flat.input_bounds(0.05)
    assert lo0 < lo5 < hi5 < hi0  # clipping the tails narrows the range


def test_tail_clipping_makes_adwin_react_sooner():
    rng = np.random.default_rng(0)
    calm = list(60 + rng.normal(0, 2, 300))
    stream = calm + [52.0] * 40  # a modest, lasting drop after 300 calm readings

    def first_alert(q):
        lo, hi = np.quantile(calm + [10.0, 110.0], [q, 1 - q])  # rare extremes in calibration
        core = ScaledADWIN(Scaler01(lo, hi), delta=0.002, min_window_length=1, grace_period=1)
        hits = [i for i, x in enumerate(stream) if core.update(x) is not None and i >= 300]
        return hits[0] if hits else len(stream)

    assert first_alert(0.05) < first_alert(0.0)


def test_weekend_hours_get_their_own_spread(parts):
    cal = parts["calibration"]
    r = SeasonalResidual(cal, sd_by_hour=True, sd_by_daytype=True)
    assert r.sd_hour.shape == (48,)
    mon, sat = pd.Timestamp("2017-03-13 08:00"), pd.Timestamp("2017-03-18 08:00")
    assert (r.key(mon), r.key(sat)) == (8, 32)
    plain = SeasonalResidual(cal, sd_by_hour=True)
    assert plain.key(sat) == 8 and plain.sd_hour.shape == (24,)
    # fixtures have weak weekend rush hours, so the weekend 8 AM spread differs from Monday's
    assert r.sd_hour[32] != pytest.approx(r.sd_hour[8])


def test_median_zscore_resists_a_spike_in_its_window():
    from sa_adwin.detectors.zscore import RollingZScore

    t0 = pd.Timestamp("2017-03-14")
    readings = [60.0, 61.0, 59.0, 60.0, 20.0, 60.0, 61.0, 59.0, 60.0, 45.0]  # spike, then drop
    out = {}
    for center in ("mean", "median"):
        det = RollingZScore(threshold=4, window=8, min_sd=0.5, center=center)
        sig = [
            det.update(Record("A", t0 + pd.Timedelta(minutes=5 * i), x))
            for i, x in enumerate(readings)
        ]
        out[center] = sig[-1]
    assert out["mean"] is None  # the old spike inflates the sd, hiding the drop
    assert out["median"] is not None and out["median"].direction == -1
    with pytest.raises(ValueError):
        RollingZScore(center="mode")


def test_hybrid_alerts_at_once_on_a_huge_drop_and_otherwise_matches_sa_adwin(parts):
    from sa_adwin.detectors.sa_adwin import SAADWIN, SAADWINFast

    cal = parts["calibration"]
    kw = {"sd_by_hour": True, "adwin": {"min_window_length": 1, "grace_period": 1}}
    calm = parts["validation"].head(500)
    sa = run_stream(replay(calm), lambda _: SAADWIN(cal, 0.5, **kw), "sa")
    fast = run_stream(replay(calm), lambda _: SAADWINFast(cal, 0.5, fast_z=1e9, **kw), "f")
    assert [(s.ts, s.direction) for s in sa] == [(s.ts, s.direction) for s in fast]
    drop = _with_drop(parts["validation"], "2017-03-14 12:00", 30, factor=0.3)
    sig = run_stream(replay(drop), lambda _: SAADWINFast(cal, 0.002, fast_z=4, **kw), "f")
    assert any(s.ts == pd.Timestamp("2017-03-14 12:00") and s.direction == -1 for s in sig)


def test_mad_spread_ignores_a_calibration_incident(parts):
    # a rush-hour incident in calibration week 2 (where spreads are measured) widens the SD
    # spread for that hour far more than the MAD one (v4, F17)
    cal = parts["calibration"]
    t0 = cal["ts"].min().normalize() + pd.Timedelta(days=8, hours=17)
    hit = _with_drop(cal, t0, 60, factor=0.3)
    sd = [SeasonalResidual(c, sd_by_hour=True).sd_hour[17] for c in (cal, hit)]
    mad = [SeasonalResidual(c, sd_by_hour=True, spread="mad").sd_hour[17] for c in (cal, hit)]
    assert sd[1] / sd[0] > 2 * (mad[1] / mad[0])
    with pytest.raises(ValueError):
        SeasonalResidual(cal, spread="iqr")


def test_clip_cap_limits_learning_in_a_wide_hour(parts):
    cal = parts["calibration"]
    free = SeasonalResidual(cal, sd_by_hour=True)
    capped = SeasonalResidual(cal, sd_by_hour=True, clip_cap=True)
    hour = int(np.argmax(free.sd_hour))
    assert free.sd_hour[hour] > free.sd  # an hour wider than the overall spread
    ts = parts["validation"]["ts"].min().normalize() + pd.Timedelta(hours=hour)
    slot = slot_of(ts, free.m)
    before = free.hw.forecast(slot)
    for r in (free, capped):
        r.update(Record("S", ts, before - 1000.0, False))  # far below expected
    # both learned from a clipped value, the capped one from a smaller clip
    assert before - free.hw.forecast(slot) > before - capped.hw.forecast(slot) > 0


def test_fixed_bounds_make_sa_adwin_alert_sooner_on_a_sudden_drop(parts):
    # v5 (F18): bounds in spreads give a slowdown more of [0, 1] than week 2's min-max
    from sa_adwin.detectors.sa_adwin import SAADWIN

    cal = parts["calibration"]
    kw = {"sd_by_hour": True, "adwin": {"min_window_length": 1, "grace_period": 1}}
    t0 = pd.Timestamp("2017-03-14 12:00")
    drop = _with_drop(parts["validation"], t0, 60, factor=0.6)

    def first_slowdown(**extra):
        sig = run_stream(replay(drop), lambda _: SAADWIN(cal, 0.002, **kw, **extra), "sa")
        hits = [s.ts for s in sig if s.direction == -1 and s.ts >= t0]
        return hits[0] if hits else pd.Timestamp.max

    assert first_slowdown(bounds=(-6.0, 2.0)) < first_slowdown()
    assert SAADWIN(cal, **kw).core is not None  # default unchanged path still builds
    with pytest.raises(ValueError):
        SAADWIN(cal, bounds=(1.0, 2.0), **kw)

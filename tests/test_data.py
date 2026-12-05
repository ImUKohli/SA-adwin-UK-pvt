import gzip

import numpy as np
import pandas as pd
import pytest
from fixtures import INJECT_CFG, SPLIT, START, make_long, make_wide

from sa_adwin.contracts import Signal
from sa_adwin.data import ingest
from sa_adwin.data.inject import SHAPES, drop_fractions, inject, is_peak
from sa_adwin.data.split import split, week_number
from sa_adwin.data.stream import replay, run_stream


# --- S1 QC ---------------------------------------------------------------
def test_qc_fills_short_gaps_only_and_flags_them():
    wide = make_wide(n_stations=2, n_weeks=1)
    wide.iloc[100:103, 0] = np.nan  # 3-step gap -> filled
    wide.iloc[200:204, 0] = np.nan  # 4-step gap -> stays missing
    long, qc = ingest.quality_check(wide, min_observed=0.9, max_fill_steps=3)
    s0 = long[long["station"] == "S0"].reset_index(drop=True)
    assert s0.loc[100:102, "imputed"].all() and s0.loc[100:102, "speed"].notna().all()
    assert s0.loc[200:203, "speed"].isna().all() and not s0.loc[200:203, "imputed"].any()
    assert qc.set_index("station").loc["S0", "long_gap_steps"] == 4


def test_qc_drops_station_under_threshold():
    wide = make_wide(n_stations=2, n_weeks=1)
    wide.iloc[::5, 1] = np.nan  # 80% observed
    long, qc = ingest.quality_check(wide, min_observed=0.9)
    assert set(long["station"]) == {"S0"}
    assert ingest.choose_stations(qc, 5) == ["S0"]


def test_load_pems_dir_parses_clearinghouse_format(tmp_path):
    lines = [
        "02/27/2017 00:00:00,400001,4,101,N,ML,0.5,10,100,50,0.05,64.5",
        "02/27/2017 00:05:00,400001,4,101,N,ML,0.5,10,0,50,0.05,61.0",  # imputed by PeMS
        "02/27/2017 00:00:00,400002,4,101,N,OR,0.5,10,100,50,0.05,30.0",  # on-ramp, dropped
    ]
    path = tmp_path / "d04_text_station_5min_2017_02_27.txt.gz"
    with gzip.open(path, "wt") as f:
        f.write("\n".join(lines) + "\n")
    wide = ingest.load_pems_dir(tmp_path, START, n_weeks=1)
    assert list(wide.columns) == ["400001"]
    assert wide.iloc[0, 0] == 64.5 and np.isnan(wide.iloc[1, 0])
    assert len(wide) == 2016


# --- S2 split ------------------------------------------------------------
def test_split_weeks_are_disjoint_and_complete():
    long = make_long(n_stations=1)
    parts = split(long, START, SPLIT)
    assert sum(len(p) for p in parts.values()) == len(long)
    assert set(week_number(parts["validation"]["ts"], START)) == {3}
    assert parts["test"]["ts"].min() > parts["validation"]["ts"].max()


# --- S3 inject -----------------------------------------------------------
def _drop(shape, speeds=None, n=6, s=0.5, rec=3, ff=60.0):
    speeds = np.full(n + rec, 60.0) if speeds is None else speeds
    return drop_fractions(shape, speeds, n, s, rec, ff)


def test_drop_shapes():
    assert np.allclose(_drop("step", n=3), [0.5, 0.5, 0.5, 0.375, 0.25, 0.125])
    ramp = _drop("ramp", rec=0)
    assert ramp[0] < ramp[1] < ramp[2] and np.allclose(ramp[2:], 0.5)
    queue = _drop("queue", rec=0)
    assert (
        np.all(np.diff(queue) > 0) and np.isclose(queue[0], 0.5 / 3) and np.isclose(queue[-1], 0.5)
    )
    assert np.allclose(_drop("stop_and_go", rec=0), [0.5, 0.25] * 3)
    with pytest.raises(ValueError):
        _drop("teleport")


def test_jam_shape_caps_speed_but_stays_visible_in_slow_traffic():
    fast, slow = np.full(9, 70.0), np.full(9, 30.0)
    d_fast, d_slow = _drop("jam", fast, ff=65), _drop("jam", slow, ff=65)
    assert np.allclose((fast * (1 - d_fast))[:6], 0.5 * 65)  # pulled to jam speed
    assert np.allclose(d_slow[:6], 0.25)  # already below jam speed: still drops s/2
    assert np.all(d_slow[6:] < d_slow[5]) and np.all(d_slow > 0)


def test_inject_labels_follow_rules():
    test = split(make_long(n_stations=3), START, SPLIT)["test"]
    series, labels = inject(test, INJECT_CFG, seed=1, start=START)
    assert len(labels) == 3 * 3 * 6  # stations x weeks x per_station_week
    assert set(labels["severity"]) <= {0.2, 0.35, 0.5}
    assert labels["peak"].mean() == 0.5
    assert is_peak(pd.DatetimeIndex(labels.loc[labels["peak"], "onset"])).all()
    for _, g in labels.groupby("station"):
        assert (g["onset"].diff().dropna() >= pd.Timedelta(hours=12)).all()
        counts = g["shape"].value_counts().reindex(SHAPES, fill_value=0)
        assert counts.max() - counts.min() <= 1  # shapes balanced per station


def test_inject_never_touches_imputed_readings():
    test = split(make_long(n_stations=2), START, SPLIT)["validation"].reset_index(drop=True)
    test.loc[test.index % 3 == 0, "imputed"] = True  # most windows now contain an imputed step
    test.loc[test["ts"].dt.dayofweek >= 3, "imputed"] = False  # leave Thu-Sun clean
    series, labels = inject(test, INJECT_CFG, seed=2, start=START)
    merged = series.merge(test[["station", "ts", "imputed"]], on=["station", "ts"])
    assert len(labels) > 0
    assert not (merged["injected"] & merged["imputed_y"]).any()


def test_inject_changes_only_incident_windows_and_is_seeded():
    test = split(make_long(n_stations=2), START, SPLIT)["test"].sort_values(["station", "ts"])
    a, la = inject(test, INJECT_CFG, seed=7, start=START)
    b, lb = inject(test, INJECT_CFG, seed=7, start=START)
    pd.testing.assert_frame_equal(la, lb)
    changed = ~np.isclose(a["speed"].to_numpy(), test["speed"].to_numpy())
    assert (changed <= a["injected"].to_numpy()).all()
    assert (
        a.loc[a["injected"], "speed"].to_numpy() < test["speed"].to_numpy()[a["injected"]]
    ).all()


# --- S4 replay -----------------------------------------------------------
def test_replay_is_time_ordered_and_skips_missing():
    long = make_long(n_stations=2, n_weeks=1)
    long.loc[5, "speed"] = np.nan
    recs = list(replay(long))
    assert len(recs) == len(long) - 1
    assert all(a.ts <= b.ts for a, b in zip(recs[:-1], recs[1:], strict=True))


def test_detector_never_sees_future_values():
    long = make_long(n_stations=2, n_weeks=1)
    latest = {"ts": None}

    class Spy:
        name = "spy"

        def __init__(self, station):
            self.station, self.seen = station, []

        def update(self, rec):
            assert rec.station == self.station
            assert latest["ts"] is None or rec.ts >= latest["ts"]
            latest["ts"] = rec.ts
            self.seen.append(rec.ts)
            return Signal(rec.station, rec.ts, self.name, -1) if rec.speed < 40 else None

    sigs = run_stream(replay(long), Spy, "spy")
    assert sigs and all(s.direction == -1 for s in sigs)


def test_run_stream_rejects_backdated_signal():
    class Cheater:
        name = "cheat"

        def __init__(self, station):
            pass

        def update(self, rec):
            return Signal(rec.station, rec.ts - pd.Timedelta(minutes=5), self.name, -1)

    with pytest.raises(ValueError):
        run_stream(replay(make_long(n_stations=1, n_weeks=1)), Cheater, "cheat")


# --- S3 visual check -----------------------------------------------------
def test_injection_plot_is_reproducible_and_balanced():
    from sa_adwin.plots import pick_incidents, plot_injections

    long = split(make_long(n_stations=3), START, SPLIT)["validation"]
    injected, labels = inject(long, INJECT_CFG, seed=3, start=START)
    a, b = pick_incidents(labels, 1, seed=0), pick_incidents(labels, 1, seed=0)
    pd.testing.assert_frame_equal(a, b)
    assert not a.duplicated(["shape", "peak"]).any() and a["peak"].any() and (~a["peak"]).any()
    fig = plot_injections(long, injected, a)
    assert len([ax for ax in fig.axes if ax.lines]) == len(a)


def test_wide_csv_loader_keeps_only_the_window(tmp_path):
    idx = pd.date_range("2022-03-28", "2022-06-05 23:55", freq="5min")
    df = pd.DataFrame({"400001": 60.0, "400002": 0.0}, index=idx)
    df.index.name = "Timestamp"
    df.to_csv(tmp_path / "speed.csv")
    wide = ingest.load_wide_csv(tmp_path / "speed.csv", "2022-04-04", n_weeks=1, chunksize=1000)
    assert len(wide) == 2016 and wide.index[0] == pd.Timestamp("2022-04-04")
    assert (wide["400001"] == 60).all() and wide["400002"].isna().all()  # zeros -> missing


def test_random_station_selection_is_seeded_and_uses_kept_only():
    qc = pd.DataFrame({"station": [f"S{i}" for i in range(50)], "observed": 1.0, "kept": True})
    qc.loc[:9, "kept"] = False
    a = ingest.choose_stations(qc, 10, "random", seed=7)
    assert a == ingest.choose_stations(qc, 10, "random", seed=7) and len(a) == 10
    assert not set(a) & {f"S{i}" for i in range(10)}
    assert a != ingest.choose_stations(qc, 10, "random", seed=8)
    assert ingest.choose_stations(qc, 3) == ["S10", "S11", "S12"]  # Study 1 rule unchanged

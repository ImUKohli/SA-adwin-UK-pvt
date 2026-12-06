"""Own additive Holt-Winters (F5) and the robust seasonal residual built on it (F4, F8)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sa_adwin.contracts import STEP_MINUTES, STEPS_PER_WEEK, Record

_EPOCH_NS = pd.Timestamp("1970-01-05").value  # a Monday, so weekly slots start Monday 00:00
_STEP_NS = STEP_MINUTES * 60 * 10**9


def slot_of(ts: pd.Timestamp, m: int) -> int:
    """Position in the season from the clock, so gaps (e.g. daylight saving) cannot shift it."""
    return ((pd.Timestamp(ts).value - _EPOCH_NS) // _STEP_NS) % m


def _spread(x: np.ndarray, how: str) -> float:
    """Population SD, or 1.4826 x median absolute deviation (equal to the SD for normal data)."""
    if how == "sd":
        return float(x.std())  # v3: ndarray.std, population SD
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


class HoltWinters:
    """Additive level + trend + season; O(1) per update, memory fixed at m seasonal terms."""

    def __init__(
        self, alpha: float, beta: float, gamma: float, level: float, trend: float, season
    ) -> None:
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.level, self.trend = level, trend
        self.season = np.array(season, dtype=float)

    def forecast(self, slot: int) -> float:
        return self.level + self.trend + self.season[slot]

    def update(self, y: float, slot: int) -> None:
        base, s = self.level + self.trend, self.season[slot]
        level = self.alpha * (y - s) + (1 - self.alpha) * base
        self.trend = self.beta * (level - self.level) + (1 - self.beta) * self.trend
        self.season[slot] = self.gamma * (y - base) + (1 - self.gamma) * s
        self.level = level


class SeasonalResidual:
    """Actual minus expected speed, one step ahead.

    Robust update (F4): a residual beyond k * sd is clipped before Holt-Winters learns
    from it. alpha is set in the config, not fitted to one-step error (F8).
    With sd_by_hour, "sd" is the residual spread for that hour of the day (F13), so a
    rush-hour wobble and a night-time one are judged on their own scale. With sd_by_daytype
    as well, weekend hours get their own spreads (v3, F14): weekends have no rush hour.
    v4 (F17), both off by default so v3 runs are unchanged: spread="mad" measures each spread
    as 1.4826 x median absolute deviation, so real incidents in the calibration weeks (most of
    them in rush hour) do not widen it; clip_cap=True limits the robust clip to k x the overall
    spread, so Holt-Winters cannot learn a large part of a rush-hour incident.
    """

    def __init__(
        self,
        cal: pd.DataFrame,
        m: int = STEPS_PER_WEEK,
        alpha: float = 0.001,
        beta: float = 0.0,
        gamma: float = 0.05,
        k: float = 3.0,
        robust: bool = True,
        sd_by_hour: bool = False,
        sd_by_daytype: bool = False,
        spread: str = "sd",
        clip_cap: bool = False,
    ) -> None:
        if spread not in ("sd", "mad"):
            raise ValueError(f"spread must be 'sd' or 'mad', not {spread!r}")
        self.m, self.k, self.robust, self.clip_cap = m, k, robust, clip_cap
        self.daytype = sd_by_hour and sd_by_daytype
        self.sd_hour: np.ndarray | None = None
        cal = cal.dropna(subset=["speed"])
        ts = pd.DatetimeIndex(cal["ts"])
        speed = cal["speed"].to_numpy(float)
        slots = ((ts.as_unit("ns").asi8 - _EPOCH_NS) // _STEP_NS) % m  # slot_of, vectorised
        first = np.asarray(ts < ts.min() + pd.Timedelta(weeks=1))

        # sd and bounds come from week 2 forecast with a model that saw only week 1.
        self.hw = self._init(speed[first], slots[first], alpha, beta, gamma)
        self.sd = np.inf  # no clipping until sd is known
        keys = (np.asarray(ts.hour) + 24 * (self.daytype & (np.asarray(ts.dayofweek) >= 5)))[~first]
        res = np.array(
            [
                self._step(y, s, h)
                for y, s, h in zip(speed[~first], slots[~first], keys, strict=True)
            ]
        )
        self.sd = max(_spread(res, spread), 1e-6)
        if sd_by_hour:
            n_keys = 48 if self.daytype else 24
            groups = pd.Series(res).groupby(keys)
            by_key = (
                groups.std(ddof=0)  # v3 path, kept exactly
                if spread == "sd"
                else groups.agg(lambda x: _spread(x.to_numpy(), "mad"))
            ).reindex(range(n_keys))
            self.sd_hour = np.maximum(by_key.fillna(self.sd).to_numpy(), 0.1 * self.sd)
        self._week2 = np.array([self.normalise(r, h) for r, h in zip(res, keys, strict=True)])
        self.hw = self._init(speed, slots, alpha, beta, gamma)

    def _init(self, speed, slots, alpha, beta, gamma) -> HoltWinters:
        level = float(speed.mean())
        season = pd.Series(speed).groupby(slots).mean().reindex(range(self.m)) - level
        season = season.interpolate(limit_direction="both")  # slots with no calibration reading
        return HoltWinters(alpha, beta, gamma, level, 0.0, season)

    def key(self, ts: pd.Timestamp) -> int:
        """Which spread applies: the hour, plus 24 on weekends with sd_by_daytype."""
        return ts.hour + (24 if self.daytype and ts.dayofweek >= 5 else 0)

    def scale_at(self, hour: int) -> float:
        """The residual spread used for this hour: per hour if sd_by_hour, else one value."""
        return float(self.sd_hour[hour]) if self.sd_hour is not None else self.sd

    def normalise(self, res: float, hour: int) -> float:
        """Residual in units of its hour's spread with sd_by_hour; unchanged otherwise."""
        return res / self.sd_hour[hour] if self.sd_hour is not None else res

    def input_bounds(self, quantile: float = 0.0) -> tuple[float, float]:
        """Scaling bounds for ADWIN from week-2 (out-of-sample) residuals, F2 and F13.

        quantile 0 gives the min and max; larger values clip the rarest tails.
        """
        lo, hi = np.quantile(self._week2, [quantile, 1 - quantile])
        return float(lo), float(hi)

    def _step(self, speed: float, slot: int, hour: int) -> float:
        expected = self.hw.forecast(slot)
        res = speed - expected
        scale = self.scale_at(hour)
        limit = self.k * (min(scale, self.sd) if self.clip_cap else scale)
        learn = expected + min(max(res, -limit), limit) if self.robust else speed
        self.hw.update(learn, slot)
        return res

    def update(self, record: Record) -> float:
        return self._step(record.speed, slot_of(record.ts, self.m), self.key(record.ts))

"""Baseline: ADWIN on raw speed. Also holds the scaling and ADWIN wrapper SA-ADWIN shares."""

from __future__ import annotations

import numpy as np
import pandas as pd
from river.drift import ADWIN

from sa_adwin.contracts import Record, Signal


class Scaler01:
    """Map to [0, 1] with fixed calibration bounds, then clip (F2)."""

    def __init__(self, lo: float, hi: float) -> None:
        self.lo, self.span = lo, max(hi - lo, 1e-9)

    def __call__(self, x: float) -> float:
        return min(max((x - self.lo) / self.span, 0.0), 1.0)


class ScaledADWIN:
    """River ADWIN on scaled input, clock=1 (F1). Returns the mean shift on a cut, else None."""

    def __init__(self, scaler: Scaler01, delta: float, clock: int = 1, **adwin) -> None:
        self.scaler = scaler
        self.adwin = ADWIN(delta=delta, clock=clock, **adwin)

    def update(self, x: float) -> float | None:
        before = self.adwin.estimation
        self.adwin.update(self.scaler(x))
        return self.adwin.estimation - before if self.adwin.drift_detected else None


def shift_signal(record: Record, name: str, shift: float | None) -> Signal | None:
    if shift is None:
        return None
    return Signal(record.station, record.ts, name, 1 if shift > 0 else -1, abs(shift))


class VanillaADWIN:
    name = "adwin_vanilla"

    def __init__(
        self, cal: pd.DataFrame, delta: float = 0.002, quantile: float = 0.0, **adwin
    ) -> None:
        # quantile 0 scales by the calibration min and max; larger clips rare tails (F13)
        lo, hi = np.nanquantile(cal["speed"].to_numpy(float), [quantile, 1 - quantile])
        self.core = ScaledADWIN(Scaler01(float(lo), float(hi)), delta, **adwin)

    def update(self, record: Record) -> Signal | None:
        return shift_signal(record, self.name, self.core.update(record.speed))

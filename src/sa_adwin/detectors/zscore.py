"""Baseline: rolling Z-score of the current speed against the previous `window` readings.

center="median" (v3, F14) uses the median and 1.4826 x median absolute deviation, so an
incident already inside the window inflates the spread less: the Z-score counterpart of the
Holt-Winters robust update.
"""

from __future__ import annotations

from collections import deque
from math import fsum, sqrt
from statistics import median

import pandas as pd

from sa_adwin.contracts import Record, Signal


class RollingZScore:
    name = "zscore"

    def __init__(
        self,
        cal: pd.DataFrame | None = None,
        threshold: float = 3.0,
        window: int = 12,
        min_sd: float = 1.0,
        center: str = "mean",
    ) -> None:
        if center not in ("mean", "median"):
            raise ValueError(f"center must be 'mean' or 'median', not {center!r}")
        self.threshold, self.min_sd, self.center = threshold, min_sd, center
        self.past: deque[float] = deque(maxlen=window)

    def update(self, record: Record) -> Signal | None:
        signal = None
        if len(self.past) == self.past.maxlen:
            if self.center == "median":
                mid = median(self.past)
                sd = 1.4826 * median(abs(x - mid) for x in self.past)
            else:
                n = len(self.past)
                mid = fsum(self.past) / n
                sd = sqrt(fsum((x - mid) ** 2 for x in self.past) / n)
            z = (record.speed - mid) / max(sd, self.min_sd)
            if abs(z) > self.threshold:
                signal = Signal(record.station, record.ts, self.name, 1 if z > 0 else -1, abs(z))
        self.past.append(record.speed)
        return signal

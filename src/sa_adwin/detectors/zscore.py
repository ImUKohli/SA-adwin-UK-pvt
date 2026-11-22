"""Baseline: rolling Z-score of the current speed against the previous `window` readings."""

from __future__ import annotations

from collections import deque
from math import fsum, sqrt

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
    ) -> None:
        self.threshold, self.min_sd = threshold, min_sd
        self.past: deque[float] = deque(maxlen=window)

    def update(self, record: Record) -> Signal | None:
        signal = None
        if len(self.past) == self.past.maxlen:
            n = len(self.past)
            mean = fsum(self.past) / n
            sd = sqrt(fsum((x - mean) ** 2 for x in self.past) / n)
            z = (record.speed - mean) / max(sd, self.min_sd)
            if abs(z) > self.threshold:
                signal = Signal(record.station, record.ts, self.name, 1 if z > 0 else -1, abs(z))
        self.past.append(record.speed)
        return signal

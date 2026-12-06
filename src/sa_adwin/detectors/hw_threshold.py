"""Baseline: Holt-Winters residual with a fixed threshold in standard deviations."""

from __future__ import annotations

import pandas as pd

from sa_adwin.contracts import Record, Signal
from sa_adwin.detectors.holt_winters import SeasonalResidual


class HWThreshold:
    name = "hw_threshold"

    def __init__(self, cal: pd.DataFrame, threshold: float = 3.0, **hw) -> None:
        self.residual = SeasonalResidual(cal, **hw)
        self.threshold = threshold

    def update(self, record: Record) -> Signal | None:
        z = self.residual.update(record) / self.residual.scale_at(self.residual.key(record.ts))
        if abs(z) <= self.threshold:
            return None
        return Signal(record.station, record.ts, self.name, 1 if z > 0 else -1, abs(z))

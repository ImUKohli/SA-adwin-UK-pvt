"""SA-ADWIN: Holt-Winters removes the seasonal pattern, ADWIN watches the residual."""

from __future__ import annotations

import pandas as pd

from sa_adwin.contracts import Record, Signal
from sa_adwin.detectors.adwin_vanilla import ScaledADWIN, Scaler01, shift_signal
from sa_adwin.detectors.holt_winters import SeasonalResidual


class SAADWIN:
    name = "sa_adwin"

    def __init__(
        self, cal: pd.DataFrame, delta: float = 0.002, adwin: dict | None = None, **hw
    ) -> None:
        adwin = dict(adwin or {})
        quantile = adwin.pop("quantile", 0.0)  # same scaling rule as Vanilla ADWIN (F13)
        self.residual = SeasonalResidual(cal, **hw)
        self.core = ScaledADWIN(Scaler01(*self.residual.input_bounds(quantile)), delta, **adwin)

    def update(self, record: Record) -> Signal | None:
        x = self.residual.normalise(self.residual.update(record), record.ts.hour)
        return shift_signal(record, self.name, self.core.update(x))

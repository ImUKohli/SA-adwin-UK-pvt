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
        x = self.residual.normalise(self.residual.update(record), self.residual.key(record.ts))
        return shift_signal(record, self.name, self.core.update(x))


class SAADWINFast(SAADWIN):
    """Hybrid variant (v3, F14), reported separately from the four methods.

    SA-ADWIN plus an immediate alert when the residual falls more than fast_z spreads below
    expected, for sudden drops that ADWIN needs several readings to confirm.
    """

    name = "sa_adwin_fast"

    def __init__(self, cal: pd.DataFrame, delta: float = 0.002, fast_z: float = 6.0, **kw):
        super().__init__(cal, delta, **kw)
        self.fast_z = fast_z

    def update(self, record: Record) -> Signal | None:
        key = self.residual.key(record.ts)
        res = self.residual.update(record)
        shift = self.core.update(self.residual.normalise(res, key))
        z = res / self.residual.scale_at(key)
        if z < -self.fast_z:
            return Signal(record.station, record.ts, self.name, -1, -z)
        return shift_signal(record, self.name, shift)

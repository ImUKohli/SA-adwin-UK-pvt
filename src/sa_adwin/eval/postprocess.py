"""S6: one alert rule for every method (F3): drops only, then a cooldown per station."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from sa_adwin.contracts import Signal


def to_alerts(signals: Iterable[Signal], cooldown_min: float) -> pd.DataFrame:
    """Alert events (station, ts). Signals within the cooldown of an alert's start join it.

    The cooldown runs from the alert's start, so a method that keeps firing is counted
    again every `cooldown_min` minutes, as an operator would be notified again.
    """
    cooldown = pd.Timedelta(minutes=cooldown_min)
    last: dict[str, pd.Timestamp] = {}
    alerts = []
    for s in sorted((s for s in signals if s.direction < 0), key=lambda s: s.ts):
        if s.station not in last or s.ts - last[s.station] >= cooldown:
            last[s.station] = s.ts
            alerts.append((s.station, s.ts))
    return pd.DataFrame(alerts, columns=["station", "ts"])

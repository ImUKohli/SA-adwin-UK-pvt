"""The four methods (and the v3 hybrid variant), by name. Built per station from calibration."""

from sa_adwin.detectors.adwin_vanilla import VanillaADWIN
from sa_adwin.detectors.hw_threshold import HWThreshold
from sa_adwin.detectors.sa_adwin import SAADWIN, SAADWINFast
from sa_adwin.detectors.zscore import RollingZScore

METHODS = {c.name: c for c in (RollingZScore, HWThreshold, VanillaADWIN, SAADWIN, SAADWINFast)}

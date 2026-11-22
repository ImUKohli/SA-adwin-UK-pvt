"""The four methods, by name. Each is built per station from its calibration frame."""

from sa_adwin.detectors.adwin_vanilla import VanillaADWIN
from sa_adwin.detectors.hw_threshold import HWThreshold
from sa_adwin.detectors.sa_adwin import SAADWIN
from sa_adwin.detectors.zscore import RollingZScore

METHODS = {c.name: c for c in (RollingZScore, HWThreshold, VanillaADWIN, SAADWIN)}

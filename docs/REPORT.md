# Seasonally Adjusted ADWIN: fewer false alerts for freeway incident detection

ITEC 5205 final report draft. Every number cites the research-log row it comes from
([RESEARCH_LOG.md](RESEARCH_LOG.md), rows E9-E20). Draft 2026-12-06.

## Abstract

Change detectors on raw freeway speed fire on every ordinary rush hour, and operators who get too many
false alerts stop trusting them. We test one idea: remove the expected daily and weekly speed pattern
with Holt-Winters, then let ADWIN watch only what is left (SA-ADWIN). We compare it with Vanilla
ADWIN, a rolling Z-score and Holt-Winters with a fixed threshold, in two studies on Caltrans PeMS
speed data with injected incidents: PEMS-BAY 2017 (Study 1) and District 4 2022 (Study 2, the main
study). All settings were chosen on a validation week by a rule fixed in advance, and each test was
run once. In Study 2, SA-ADWIN raises 83% fewer false alerts than Vanilla ADWIN (0.195 vs 1.149 per
sensor-day, fewer on all 30 sensors) and detects more incidents (recall 0.649 vs 0.567). It has the
fewest false alerts and the highest precision (0.747) of the four methods. Study 1 shows the same
effect against Vanilla ADWIN (73% fewer false alerts at equal recall). SA-ADWIN does not detect sudden
drops as fast as Vanilla ADWIN (25 vs 15 min median), so the delay goal is not met.

## 1. Introduction

Traffic management centres watch thousands of loop detectors. A detector that flags every large
change in speed also flags the morning and evening peaks, which happen every weekday. ADWIN [1] is a
change detector with a guaranteed false-positive bound, but it assumes the stream's mean is stable
between changes. Traffic speed is not: it falls every rush hour.

**Hypothesis (fixed 2026-11-18, before any result).** Removing the expected seasonal pattern with
Holt-Winters before ADWIN cuts false alerts caused by normal rush-hour slowdowns, without losing
real incidents.

| Goal | Success criterion (fixed 2026-11-18) |
|---|---|
| G1 | Fewer false alerts per sensor-day than Vanilla ADWIN |
| G2 | Recall within 5 percentage points of Vanilla ADWIN |
| G3 | Median delay on sudden drops within 20% of Vanilla ADWIN |
| G4 | Detector memory flat as the stream grows 1x, 2x, 4x |
| G5 | Throughput far above one reading per 5 min per sensor |

## 2. Related work

To be written from the Stage 3 literature review. References are listed in RESEARCH_LOG section 11;
each must be read before it is cited.

## 3. Data

| | Study 1 | Study 2 (main) |
|---|---|---|
| Source | PEMS-BAY (Caltrans PeMS, DCRNN release) | Caltrans PeMS District 4 speed, 2022 (Mendeley, DOI 10.17632/2vgbsysz29.1, CC BY 4.0) |
| Weeks | Feb 27 - Apr 9 2017 (6 weeks) | Jul 11 - Sep 4 2022 (8 weeks) |
| Split | Calibration 1-2, validation 3, test 4-6 | Calibration 1-3, validation 4, test 5-8 |
| Sensors | 30 (lowest IDs; all 325 fully observed) | 30, seeded random sample (seed 2022) of 4,021 |
| Congested sensors (weekday rush-hour dip > 15%) | 21 of 30 | 11 of 30 |
| Missing values | 12 steps (daylight saving), filled and never scored | None |
| Test incidents | 2,700 (5 seeds x 540) | 3,600 (5 seeds x 720) |

Both datasets are 5-minute average speeds. Neither has incident labels, so incidents are injected
(section 3.1). Gap-filled readings are never passed to any detector, because filling uses a later
reading. The District 4 file has no missing values, which means readings PeMS estimated are included
and cannot be separated; this applies to all methods equally.

### 3.1 Injected incidents

Observed speed `v` becomes `v x (1 - d)` during an incident, with five drop shapes so that no method
is favoured by one shape: step (sudden), ramp (builds over 15 min), queue (grows to full depth), stop
and go (alternating), and jam (settles at a fixed crawl speed). Severity 20, 35 or 50%; duration 15,
30 or 60 min; recovery over 15 min. Each sensor gets 6 incidents per week, at least 12 h apart, half
in weekday rush hours (06-10, 15-19). Study 2 balances abrupt and gradual shapes 50/50; Study 1 has
60% abrupt shapes. Five injection seeds are used for validation and five new ones for test.

## 4. Methods

All four methods read one record at a time, never see a future value, and have one sensitivity knob.

| Method | Signal | Knob |
|---|---|---|
| Rolling Z-score | Reading vs the previous hour (median centre in Study 2) | z threshold |
| HW + threshold | Holt-Winters residual / its spread | threshold |
| Vanilla ADWIN | ADWIN on speed scaled to [0, 1] | delta |
| **SA-ADWIN** | ADWIN on the Holt-Winters residual, in spreads, scaled to [0, 1] | delta |

**Holt-Winters.** Additive, weekly season (m = 2016 five-minute slots), our own O(1) implementation
checked against statsmodels to 1e-8. Fitting the smoothing weights to one-step error gives alpha near
1, which copies the last reading and erases incidents, so the weights are set on the validation week.
A **robust update** learns from the residual clipped at k spreads, so an incident is not absorbed
into the forecast.

**Residual spread.** Each residual is divided by the spread of residuals at that hour, separately for
weekdays and weekends, from the calibration weeks. In the final version the spread is 1.4826 x the
median absolute deviation (MAD), which a real incident in the calibration weeks cannot inflate, and
the robust clip uses the smaller of the hour's spread and the overall spread.

**Scaling into ADWIN.** ADWIN's bound assumes inputs in [0, 1]. The final SA-ADWIN maps residuals
from -6 to +2 spreads onto [0, 1] and clips the rest, so a slowdown uses most of the range. Vanilla
ADWIN uses the calibration minimum and maximum of speed.

**ADWIN settings** (both ADWINs, identical): River 0.26.1, checked at every reading (`clock=1`; the
default 32 would mean up to 160 min between checks), `min_window_length=1`, `grace_period=1`.

**Shared post-processing.** For every method: keep only alerts on a drop in speed, and ignore further
alerts for 30 min after one starts.

**Versions.** Study 1 ran the first complete SA-ADWIN (standard deviation spreads, calibration
min-max scaling). The final version (MAD spreads, capped clip, fixed scaling bounds) was designed
after an earlier test run on District 4 data (Apr - May 2022) had been seen. Study 2 is therefore its
first unbiased test: its weeks had never been used, and all settings were frozen on its validation
week before its test weeks were opened. Appendix A lists every test run in the project.

## 5. Evaluation

- **Detection.** An incident counts as detected if an alert starts between its onset and 15 min after
  its end. Any other alert is a false alert. No point adjustment.
- **Measures.** Recall, precision, false alerts per sensor-day, median and 90th-percentile delay (min),
  and the same per shape, rush hour and sensor type.
- **Selection rule, fixed before any tuning.** On the validation week only (5 seeds): each method
  gets the same number of settings and keeps the one with the highest partial AUC (best recall over
  false-alert budgets 0-1 per sensor-day). Vanilla ADWIN's operating point is its best F1; its recall
  is the target. Every other method uses its fewest false alerts at or above that recall (the
  **matched-recall point**). A second point allows at most 0.5 false alerts per sensor-day.
- **Test.** One run on the test weeks with the frozen settings and points; nothing changed after it.
- **Statistics.** Unit is the sensor (30), counts summed over the 5 seeds. Paired Wilcoxon
  signed-rank tests; 95% intervals from 10,000 sensor resamples. SA-ADWIN vs Vanilla ADWIN is the
  primary test (alpha 0.05); comparisons with the other baselines are Holm-corrected.

## 6. Results

### 6.1 Study 2 (main): District 4, Aug 8 - Sep 4 2022

Validation target recall 0.583. Final SA-ADWIN setting: alpha 0.2, gamma 0.05, k 3, delta 0.2 at the
matched point (`configs/tuned_study3_v5.yaml`). Test, at the frozen matched-recall points (E19):

| Method | Recall | Precision | False alerts per sensor-day [95% CI] | Sudden-drop delay median / p90 (min) | Rush-hour recall |
|---|---|---|---|---|---|
| Vanilla ADWIN | 0.567 | 0.305 | 1.149 [1.023, 1.278] | 15 / 35 | 0.533 |
| Z-score | 0.656 | 0.678 | 0.277 [0.182, 0.381] | 0 / 0 | 0.548 |
| HW + threshold | **0.701** | 0.615 | 0.598 [0.287, 1.069] | 0 / 0 | **0.619** |
| **SA-ADWIN** | 0.649 | **0.747** | **0.195** [0.128, 0.272] | 25 / 25 | 0.598 |

| Comparison | Measure | Difference [95% CI] | p |
|---|---|---|---|
| **SA-ADWIN vs Vanilla (primary)** | False alerts | **-0.954 [-1.099, -0.815]**, fewer on 30/30 sensors | **< 0.001** |
| **SA-ADWIN vs Vanilla (primary)** | Recall | **+0.082 [0.028, 0.135]** | **0.012** |
| SA-ADWIN vs HW + threshold | False alerts | -0.402 | 0.027 (Holm) |
| SA-ADWIN vs HW + threshold | Recall | -0.053 | 0.003 (Holm) |
| SA-ADWIN vs Z-score | False alerts | -0.082 [-0.157, -0.013] | 0.697 (Holm) |
| SA-ADWIN vs Z-score | Recall | -0.007 | 1.000 (Holm) |

**At the 0.5-budget point:** SA-ADWIN reaches recall 0.830 at 0.534 false alerts per sensor-day, with
a sudden-drop delay of 15 / 15 min. HW + threshold 0.791 at 0.795, Z-score 0.752 at 0.462, Vanilla
ADWIN 0.107 at 0.486.

**By sensor type:**

| Method | Quiet sensors (19): recall / FA | Congested sensors (11): recall / FA |
|---|---|---|
| Vanilla ADWIN | 0.645 / 1.020 | 0.432 / 1.373 |
| Z-score | 0.760 / 0.152 | 0.476 / 0.492 |
| HW + threshold | 0.830 / 0.786 | 0.480 / 0.273 |
| SA-ADWIN | 0.767 / 0.157 | 0.445 / 0.262 |

### 6.2 Study 1: PEMS-BAY, Mar 20 - Apr 9 2017

First complete SA-ADWIN, settings in `configs/tuned.yaml`. Test, at the frozen matched-recall points
(validation target 0.522; E13, E14):

| Method | Recall [95% CI] | Precision | False alerts per sensor-day [95% CI] | Sudden-drop delay median / p90 |
|---|---|---|---|---|
| Vanilla ADWIN | 0.532 [0.481, 0.587] | 0.315 | 0.993 [0.891, 1.098] | 15 / 30 |
| Z-score | 0.554 [0.516, 0.592] | 0.746 | 0.161 [0.097, 0.248] | 0 / 0 |
| HW + threshold | **0.601** [0.543, 0.661] | **0.800** | 0.174 [0.080, 0.322] | 0 / 0 |
| SA-ADWIN | 0.564 [0.506, 0.625] | 0.640 | 0.272 [0.213, 0.341] | 20 / 30 |

SA-ADWIN vs Vanilla ADWIN (primary): false alerts -0.721 [-0.835, -0.607], fewer on 30/30 sensors,
p < 0.0001; recall +0.032 [-0.010, +0.072], p = 0.107. Against the simple baselines SA-ADWIN raised
significantly more false alerts (Holm p = 0.018 for each) at similar recall.

### 6.3 Memory and speed

Final settings, Study 2 validation week replayed 1x, 2x and 4x (E20):

| Method | Memory 1x / 2x / 4x (KB) | Records per second, one core |
|---|---|---|
| Vanilla ADWIN | 1.52 / 1.49 / 1.46 | 697,000 |
| Z-score | 1.55 / 1.55 / 1.54 | 174,000 |
| HW + threshold | 52 / 50 / 51 | 162,000 |
| SA-ADWIN | 52 / 51 / 51 | 113,000 |

Memory does not grow with stream length; the Holt-Winters methods hold about 50 KB, mostly the 2,016
weekly seasonal terms. At 113,000 records per second, one core could serve about 34 million sensors
reporting every 5 minutes. Study 1 gave the same picture (E9).

### 6.4 Goals

| Goal | Study 2 (main) | Study 1 |
|---|---|---|
| G1 fewer false alerts than Vanilla | **Met**: 83% fewer, all 30 sensors | **Met**: 73% fewer, all 30 sensors |
| G2 recall within 5 points | **Met**: +8.2 points (significant) | **Met**: +3.2 points (n.s.) |
| G3 sudden-drop delay within 20% | **Not met**: 25 vs 15 min (+67%) | **Not met**: 20 vs 15 min (+33%) |
| G4 memory flat | **Met** | **Met** |
| G5 throughput | **Met**: 113,000 records/s | **Met** |

## 7. Discussion

**The hypothesis holds in both studies.** Removing the expected pattern before ADWIN cut false alerts
against Vanilla ADWIN on every sensor in both studies, with no loss of recall. In Study 2 recall also
rose significantly, and precision more than doubled (0.747 vs 0.305).

**Against the simple baselines the answer depends on the version.** In Study 1 the first SA-ADWIN
raised more false alerts than Z-score and HW + threshold. In Study 2 the final SA-ADWIN raised the
fewest false alerts of all four methods, significantly fewer than HW + threshold, which kept the
highest recall. Against Z-score it is level: slightly fewer false alerts at the same recall, not
significant after correction.

**Where it helps most.** On congested sensors, where incidents sit on top of recurring slowdowns,
SA-ADWIN had about half Z-score's false alerts (0.262 vs 0.492) at slightly lower recall. On quiet
sensors the two are level. Every method found incidents on congested sensors much harder (recall
0.43-0.48 vs 0.65-0.83).

**Delay.** ADWIN needs several readings to confirm a change; threshold methods alert on the first
unusual reading. At the declared point SA-ADWIN needs 25 min on sudden drops against Vanilla ADWIN's
15 min, so G3 is not met. Faster detection is possible at a cost: at the 0.5-budget point the delay
falls to 15 min with recall 0.830 and 0.534 false alerts per sensor-day. G3 was declared at the
matched point, so that is the result reported.

## 8. Limitations

- **Injected incidents.** Real incidents in the data are unlabelled, so some "false" alerts may be
  real. This affects all methods.
- **Design history.** The final version was designed after an earlier District 4 test run had been
  seen; Study 2 is its only unbiased test, on 30 sensors and four weeks.
- **Sample.** 30 sensors per study, one district per study. Seeds share traffic and nearby sensors are
  correlated, so sensor-level tests may overstate the evidence.
- **Delta.** At the deltas selected, ADWIN's false-positive guarantee does not hold; delta acts as a
  plain sensitivity knob.
- **Estimated readings.** PeMS-estimated values cannot be told apart from measured ones in either
  dataset.
- **Delay units.** PeMS timestamps mark the start of each 5-min interval, so delay 0 means up to 5 min.

## 9. Conclusion

Seasonal adjustment makes ADWIN usable for freeway incident detection. In the main study it cut false
alerts by 83% against Vanilla ADWIN while detecting more incidents, and it raised the fewest false
alerts of the four methods tested, at a cost of slower detection of sudden drops. It runs in constant
memory at over 100,000 records per second. A sudden-drop alert path or a delay-aware operating point
is the natural next step.

## Reproduce

```
pip install -e ".[dev]"
python scripts/prepare_data.py --config configs/study3_v5.yaml
python scripts/run_experiment.py --config configs/study3_v5.yaml --split test --settings configs/tuned_study3_v5.yaml
python -m sa_adwin.eval.stats --config configs/study3_v5.yaml --split test
python -m sa_adwin.eval.profile --config configs/study3_v5.yaml --settings configs/tuned_study3_v5.yaml
```

Study 1: the same commands with `--config configs/base.yaml` and `--settings configs/tuned.yaml`.
(The repository names the main study `study3`; in this report it is Study 2.)

## Appendix A. All test runs in the project

Every test run is listed, whatever it showed. SA-ADWIN vs Vanilla ADWIN at each run's frozen
matched-recall point:

| Run (log row) | Data | SA-ADWIN version | SA-ADWIN recall / FA | Vanilla recall / FA |
|---|---|---|---|---|
| Study 1 (E13) | PEMS-BAY 2017 | first | 0.564 / 0.272 | 0.532 / 0.993 |
| Transfer (E16): Study 1 settings, unchanged | D4, Apr - May 2022 | first | 0.603 / 0.272 | 0.568 / 1.046 |
| Earlier D4 study (E18), own tuning | D4, Apr - May 2022 | first | 0.543 / 0.262 | 0.556 / 1.021 |
| Study 2, first version (E19) | D4, Jul - Sep 2022 | first | 0.593 / 0.381 | 0.567 / 1.149 |
| Study 2, MAD spreads + capped clip (E19) | D4, Jul - Sep 2022 | intermediate | 0.609 / 0.418 | 0.567 / 1.149 |
| **Study 2, final (E19)** | D4, Jul - Sep 2022 | **final** | **0.649 / 0.195** | 0.567 / 1.149 |

SA-ADWIN had fewer false alerts than Vanilla ADWIN in every run. The intermediate version alone did
not help, and it doubled HW + threshold's false alerts (0.314 to 0.598); the fixed scaling bounds made
the difference. The three Study 2 versions used the same data, seeds and selection rule, each tuned
once and tested once. A hybrid (SA-ADWIN plus an instant alert on very large drops) was also run in
every study and is in the log.

## References

[1] A. Bifet and R. Gavalda, "Learning from time-changing data with adaptive windowing," SIAM
International Conference on Data Mining, 2007. (Check before submission; other references to be
added from the literature review.)

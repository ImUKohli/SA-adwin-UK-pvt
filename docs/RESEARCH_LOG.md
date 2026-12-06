# SA-ADWIN research log

The one record of what we did, why, and what came out. The paper is written from this file.

**How to use it.** After each experiment, add a row to section 6 (never edit an old result; add a
new row that supersedes it) and a line to section 7 if the direction changed. A number may go in
the paper only if its row says **paper-ready**. [STATUS.md](STATUS.md) tracks tasks;
[DECISIONS.md](DECISIONS.md) holds the wording of F1-F11, cited here by number.

Contents: 0 Study 1 summary · 1 Question · 2 Data · 3 Incidents · 4 Methods · 5 Evaluation ·
6 Experiments · 7 Path · 8 Threats to validity · 9 Open questions · 10 Paper map · 11 References

## 0. Study 1 (PEMS-BAY 2017): completed workflow and result

Study 1 is closed as of 2026-12-05 (commit 990fb77). Nothing in it changes from here; a second
dataset is reported next to it, never in its place. Sections 1-11 hold the detail.

| Step | What we did | Where | Commits |
|---|---|---|---|
| Data | PEMS-BAY speed, Feb 27 - Apr 9 2017, 30 sensors (lowest IDs; all 325 were 100% observed) | 2 | 673d14e |
| Cleaning | Zeros to missing; fill gaps <= 15 min, flag them; drop sensors < 90% observed; never score or inject on filled readings | 2, F10 | 673d14e, afcb488 |
| Split | Calibration weeks 1-2, validation 3, test 4-6 | 2 | 673d14e |
| Incidents | 5 drop shapes x 3 severities x 3 durations, 6 per sensor-week, half in rush hour, >= 12 h apart; seeds 101-105 (val), 201-205 (test) | 3, F7 | 3d8f496 |
| Methods | Z-score, HW + threshold, Vanilla ADWIN, SA-ADWIN; own Holt-Winters checked against statsmodels | 4 | 63535c1 |
| Scoring | Drops only, 30-min cooldown; hit = alert in [onset, end + 15 min); false alerts per sensor-day | 5, F3, F11 | a9bc5da |
| Selection rule | Fixed before tuning: partial AUC, matched recall to Vanilla's best F1, equal budget | 5, F12 | 5a418ad |
| Development | v1 -> v2 (bias audit, F13) -> ablation (E11) -> v3 final (F14), all on validation | E7-E12 | 4344dc0 to 02fc248 |
| Test | One run, frozen settings, declared beforehand | E13 | 864eac0, ad7ca22 |
| Statistics | Paired Wilcoxon over 30 sensors, 95% sensor-resampling intervals, Holm for secondary | E14 | 5ff567a, 990fb77 |

**Result (test, E13-E14).** SA-ADWIN vs Vanilla ADWIN: false alerts 0.272 vs 0.993 per sensor-day,
lower on all 30 sensors (p < 0.0001); recall 0.564 vs 0.532, no significant difference (interval
-1.0 to +7.2 points). The hypothesis holds. G1, G2, G4, G5 met; G3 (sudden-drop delay) not met.
Z-score and HW + threshold raise significantly fewer false alerts than SA-ADWIN at similar recall;
the hybrid SA-ADWIN fast is the best ADWIN-based method.

**Known weaknesses, carried into Study 2's design:** sensors chosen by lowest ID; 60% of incident
shapes start abruptly (favours Z-score); only 2 calibration weeks; three development rounds on one
validation week (all tuned methods worsened on test); PEMS-BAY has no "% observed" field, so readings
PeMS estimated cannot be told from measured ones; 2017 data, one region.

Reproduce: `pip install -r requirements.txt`, then `python scripts/prepare_data.py`,
`python scripts/run_experiment.py --split test --settings configs/tuned.yaml` and
`python -m sa_adwin.eval.stats --split test`, all with `--config configs/base.yaml`.

## 1. Question

**Problem.** Change detectors on raw traffic speed fire on ordinary rush hours. Operators who get
many false alerts stop trusting them (alert fatigue).

**Hypothesis (fixed 2026-11-18, before any result).** Removing the expected seasonal pattern with
Holt-Winters before ADWIN cuts false alerts caused by normal rush-hour slowdowns, without losing
real incidents.

| Goal | Success criterion (fixed 2026-11-18) |
|---|---|
| G1 | Fewer false alerts per station-day than Vanilla ADWIN, overall and in rush hours |
| G2 | Recall within 5 percentage points of Vanilla ADWIN |
| G3 | Median latency within 20% of Vanilla ADWIN for sudden drops |
| G4 | Detector memory flat as the stream grows 1x, 2x, 4x |
| G5 | Throughput far above one reading per 5 min per station |

A negative result is a valid outcome and is reported as found.

## 2. Data

| Item | Value |
|---|---|
| Source | PEMS-BAY (DCRNN release of Caltrans PeMS), average speed in mph, 5-min steps |
| Full file | 52,116 rows x 325 sensors, 2017-01-01 to 2017-06-30; zero or missing share 0.00003 |
| Study window | 2017-02-27 (Mon) to 2017-04-09, 6 weeks, no US federal holiday (Cesar Chavez Day, a California holiday, is Mar 31, in test) |
| Coverage | 12,084 of 12,096 steps. The missing 12 are 02:00-02:55 on 2017-03-12 (daylight saving) |
| Quality check | Keep sensors >= 90% observed (325 of 325 kept); fill gaps <= 3 steps and mark them imputed |
| Sensors used | 30. All 325 tie at 100% of available steps, so these are the **30 lowest sensor IDs** |
| Congestion | Median weekday rush-hour dip above 15%: 21 of the 30 (228 of all 325). Calibration weeks only |
| Split | Weeks 1-2 calibration (120,960 rows), week 3 validation (60,480), weeks 4-6 test (181,440) |

Why not newer PeMS data: F6. The **test weeks have not been scored by any method** as of 2026-11-21.

## 3. Injected incidents

PEMS-BAY has no incident labels, so incidents are injected and the labels are known exactly (S3,
`data/inject.py`). With severity `s`, observed speed `v` becomes `v * (1 - d)`:

| Shape | Drop fraction `d` at incident step i = 0..n-1 | Intended picture |
|---|---|---|
| step | `s` | Sudden blockage |
| ramp | `s * min(1, (i+1)/3)` | Builds over 15 min |
| queue | `s * (1/3 + 2/3 * i/(n-1))` | Queue growing |
| stop_and_go | `s`, then `s/2`, alternating | Stop-and-go waves |
| jam | `max(1 - (1-s)*F/v, s/2)`, F = sensor's 85th-percentile speed in the split | Fixed crawl speed |

Then linear recovery over 3 steps (15 min); `d` is capped at 0.9.

| Factor | Values |
|---|---|
| Severity | 20, 35, 50% |
| Duration | 15, 30, 60 min |
| Rate and timing | 6 per sensor-week; half start in weekday peaks (06-10, 15-19) |
| Spacing | >= 12 h between onsets at a sensor |
| Exclusions | Never on missing or imputed readings |
| Balance | Severity, duration and shape each balanced on their own, not fully crossed |
| Seeds | Validation 101; test 201-205 |
| Counts | Validation 180 (36 per shape); each test seed 540 (108 per shape); exactly 50% peak |

Changed on 2026-11-18, before any detector existed: 2 to 6 incidents per sensor-week, 24 h to 12 h
spacing, two onset types to five shapes. Severity tiers are assumptions loosely anchored on
lane-blocking capacity loss; speed loss is not capacity loss.

## 4. Methods

All four see one record at a time, emit two-sided signals, and never receive imputed records (F10).
Each has one sensitivity knob.

| Method | Rule | Knob | Fixed settings |
|---|---|---|---|
| Z-score | abs(z) of the reading vs the previous 12 (1 h) | threshold | sd floor 1.0 mph |
| HW + threshold | abs(residual) / sd | threshold | HW settings below |
| Vanilla ADWIN | ADWIN on scaled speed | delta | clock 1, min_window_length 1, grace_period 1 |
| SA-ADWIN (ours) | ADWIN on scaled HW residual | delta | Same ADWIN and HW settings |

**Holt-Winters** (own code, F5), additive, season length m, clock-based slot:
forecast `l + b + s[slot]`; with `base = l + b`:
`l' = a(y - s) + (1-a)base`, `b' = B(l' - l) + (1-B)b`, `s' = g(y - base) + (1-g)s`.
Current settings, **not tuned**: m = 2016 (weekly), a = 0.001, B = 0, g = 0.05.

- **Initial state:** mean and per-slot mean over calibration weeks 1-2, zero trend.
- **Residual sd and scaling bounds:** from week 2, forecast by a model initialised on week 1 only.
- **Robust update (F4):** learn from the residual clipped at 3 sd.
- **Scaling (F2):** to [0, 1] with fixed calibration min and max, then clipped. Both ADWINs.
- **ADWIN direction:** sign of the change in ADWIN's mean estimate at a cut.
- **Warm-up:** none before validation; clean week 3 is replayed, unscored, before test.

**Shared filter (S6, F3, F11):** keep drops only; 30-min cooldown from the alert's start.

## 5. Evaluation

- Event-based, no point-adjust. An incident is **detected** if an alert starts in
  [onset, end + 15 min). An alert in no such window of its sensor is a **false alert**.
- Report recall, precision, false alerts per station-day (overall and weekday peaks), and median
  and p90 latency; then recall and latency per shape, severity, duration and peak/off-peak.
- **Headline:** false alerts per method at Vanilla ADWIN's chosen recall, with the full curve.
- **Selection rule (F12).** Fixed 2026-11-21, after E6 (untuned validation sweep) had been seen, but
  before any tuning and before any test result:
  - **R1 Data.** Validation week only, 5 injection seeds (101-105), counts pooled over sensors and seeds.
  - **R2 Budget.** 12 settings x 16 knob values per method. SA-ADWIN inherits Vanilla ADWIN's tuned
    ADWIN settings, so only its input differs; its 12 settings are Holt-Winters ones (m, alpha).
  - **R3 Setting.** Highest partial AUC: mean best recall over false-alert budgets from 0 to 1 per
    station-day. Ties go to the first in the grid.
  - **R4 Reference.** Vanilla ADWIN's point is its highest F1; its recall is the target R*.
  - **R5 Other methods.** Fewest false alerts with recall >= R*. If none, highest recall, reported as
    not reaching R*. Secondary point for all: highest recall with <= 0.5 false alerts per station-day.
  - **R6 Test.** Run once with frozen settings and points; report the full curves, no reselection.
- **Significance:** paired Wilcoxon signed-rank test over sensors, averaging the 5 seeds per sensor
  first (seeds reuse the same traffic, so they are not independent samples).
- Reproduce: `pip install -r requirements.txt`, then `scripts/prepare_data.py`, then
  `scripts/run_experiment.py`, each with `--config configs/base.yaml`. Python 3.12.10,
  River 0.26.1, pandas 2.3.3, numpy 2.3.5.

## 6. Experiments

Status: **exploratory** (guides design, do not cite) · **preliminary** (reproducible, untuned) ·
**paper-ready** (frozen settings, reproducible).

| ID | Date | Question | Result | Conclusion | Status |
|---|---|---|---|---|---|
| E1 | 11-21 | Does our HW match a reference? | Matches statsmodels to 1e-8 relative, m = 288 and 2016 (`tests/test_detectors.py`) | Implementation correct | preliminary |
| E2 | 11-21 | Do labels depend on the environment? | All 6 label files identical on Python 3.10 and 3.12 | Reproducible. pandas 3 cannot read the .h5, so it is pinned below 3 | exploratory |
| E3 | 11-21 | Should HW be fitted to one-step error, as planned? | statsmodels, m = 288, 4 sensors: alpha 0.963, 0.992, 0.990, 0.929; 0.8-7.1% of a sustained drop left after one step | No. Use a small alpha (F8) | exploratory, script not kept |
| E4 | 11-21 | Can ADWIN see a 60-min, 70% drop at 5-min data? | Synthetic, one sensor: neither ADWIN at delta 0.002 or 0.05 with default windows. Min window 1 and delta 0.9: both at +15 min | Short events are near ADWIN's limit (F9) | exploratory, script not kept |
| E5 | 11-21 | Does everything run end to end (Gate 1)? | 1 sensor, 4 methods, metrics CSV written | Pipeline works; 6 incidents say nothing about quality | preliminary |
| E6 | 11-21 | First sweep, validation week, 30 sensors, 180 incidents | Table below | Hypothesis supported against Vanilla ADWIN; simpler baselines better | preliminary |

**E6 detail.** Commit 24d15ae, `python scripts/run_experiment.py --config configs/base.yaml`, seed 101.
FA = false alerts per station-day. Latency = median minutes. Nothing tuned.

| Z-score thr | Recall | Prec. | FA | Lat. | | HW thr | Recall | Prec. | FA | Lat. |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.844 | 0.112 | 5.795 | 0 | | 1 | 0.933 | 0.347 | 2.771 | 0 |
| 3 | 0.872 | 0.258 | 2.148 | 0 | | 1.5 | 0.867 | 0.470 | 1.471 | 0 |
| 4 | 0.844 | 0.387 | 1.148 | 0 | | 2 | 0.783 | 0.546 | 0.948 | 0 |
| 5 | 0.783 | 0.480 | 0.729 | 0 | | 2.5 | 0.694 | 0.635 | 0.571 | 0 |
| 6 | 0.739 | 0.576 | 0.467 | 0 | | 3 | 0.606 | 0.677 | 0.405 | 0 |
| 8 | 0.578 | 0.675 | 0.238 | 0 | | 4 | 0.444 | 0.743 | 0.210 | 0 |
| 10 | 0.533 | 0.780 | 0.129 | 0 | | 5 | 0.317 | 0.761 | 0.129 | 0 |
| 14 | 0.317 | 0.864 | 0.043 | 0 | | 6 | 0.217 | 0.800 | 0.071 | 0 |

| delta | Vanilla: Recall | Prec. | FA | Lat. | | SA-ADWIN: Recall | Prec. | FA | Lat. |
|---|---|---|---|---|---|---|---|---|---|
| 0.002 | 0.056 | 0.089 | 0.486 | 27.5 | | 0.083 | 0.556 | 0.057 | 35.0 |
| 0.02 | 0.161 | 0.201 | 0.548 | 50.0 | | 0.111 | 0.500 | 0.095 | 42.5 |
| 0.05 | 0.161 | 0.182 | 0.619 | 45.0 | | 0.122 | 0.423 | 0.143 | 35.0 |
| 0.1 | 0.206 | 0.209 | 0.667 | 35.0 | | 0.133 | 0.407 | 0.167 | 40.0 |
| 0.3 | 0.283 | 0.244 | 0.752 | 30.0 | | 0.233 | 0.447 | 0.248 | 30.0 |
| 0.5 | 0.400 | 0.308 | 0.771 | 25.0 | | 0.322 | 0.479 | 0.300 | 30.0 |
| 0.7 | 0.461 | 0.319 | 0.843 | 20.0 | | 0.350 | 0.447 | 0.371 | 25.0 |
| 0.9 | 0.528 | 0.337 | 0.890 | 20.0 | | 0.394 | 0.436 | 0.438 | 25.0 |

Reading E6:
- Near recall 0.40, SA-ADWIN (0.9) raises 0.438 FA against 0.771 for Vanilla (0.5): 43% fewer.
- SA-ADWIN's highest recall is 0.394; Vanilla reaches 0.528. G2 and G3 are at risk.
- For every ADWIN point, some Z-score point has both higher recall and fewer false alerts.
- One seed and no confidence intervals: directions, not findings.

| E7 | 11-29 | Tuning by rule F12 | Table below; settings in `configs/tuned.yaml` | SA-ADWIN beats Vanilla ADWIN on false alerts at almost equal recall; simple baselines still ahead | preliminary (validation) |

**E7 detail.** Commit 457e0ba, `python scripts/run_experiment.py --tune`, then
`--settings configs/tuned.yaml` for the curves. Validation week, seeds 101-105, 30 sensors, 900
incidents, counts pooled. Chosen settings:

| Method | Setting chosen (of 12) | pAUC best / median |
|---|---|---|
| Z-score | window 12, sd floor 0.5 | 0.638 / 0.609 |
| HW + threshold | m 2016, alpha 0.02 | 0.577 / 0.552 |
| Vanilla ADWIN | min window 1, grace 1, max buckets 20 | 0.166 / 0.138 |
| SA-ADWIN | m 288, **alpha 0.1** (largest in grid), Vanilla's ADWIN settings | 0.351 / 0.304 |

Operating points (R4-R5). Target recall R* = 0.522, Vanilla ADWIN's best F1 (delta 0.99).

| Method | Matched-recall point | Recall | FA | Lat. | | FA <= 0.5 point | Recall | FA |
|---|---|---|---|---|---|---|---|---|
| Vanilla ADWIN | delta 0.99 | 0.522 | 0.931 | 20 | | delta 0.002 | 0.071 | 0.454 |
| SA-ADWIN | delta 0.99, **does not reach R*** | 0.507 | 0.741 | 20 | | delta 0.6 | 0.406 | 0.494 |
| HW + threshold | threshold 4 | 0.524 | 0.269 | 0 | | threshold 3 | 0.672 | 0.458 |
| Z-score | threshold 12 | 0.528 | 0.110 | 0 | | threshold 7 | 0.683 | 0.409 |

Reading E7 (validation only; the test weeks are still unopened):
- G1 direction holds: SA-ADWIN 0.741 vs 0.931 false alerts per station-day, 20% fewer.
- SA-ADWIN misses R* by 1.5 points (0.507 vs 0.522). G2 allows 5 points, but R5 still marks it
  "does not reach". Median latency is equal (20 min); G3 (sudden drops only) is not computed yet.
- At a budget of 0.5 false alerts per day, SA-ADWIN catches 41% and Vanilla 7%.
- Z-score and HW + threshold reach the same recall with 7x and 3x fewer false alerts than
  SA-ADWIN, with a reported latency of 0 (the onset step itself).
- **Grid edges.** SA-ADWIN's winner is the largest alpha tried, and Vanilla's reference is the
  largest delta. Better settings may lie outside the grid. Extending it now would be a post-hoc change
  and must be logged as such if the team decides to.
- **F8 revisited.** Tuning preferred alpha 0.1 with a daily season: Holt-Winters adapts within about
  an hour. SA-ADWIN may gain more from removing the local level than from seasonality. Needs an
  ablation before the paper claims a seasonal effect.

| E8 | 11-29 | Which incidents does each method catch, and G3? | Table below | SA-ADWIN has the best rush-hour recall; Z-score fails on gradual drops; G3 met | preliminary (validation) |
| E9 | 11-29 | G4 memory and G5 throughput | Memory flat 1x-4x; >= 237k records/s per core | G4 and G5 met for all four | preliminary |

**E8 detail.** `python scripts/run_experiment.py --settings configs/tuned.yaml`, validation, seeds
101-105, 900 incidents, recall at each method's matched-recall point (E7):

| Method | step | ramp | queue | stop&go | jam | 20% | 50% | 15 min | 60 min | off-peak | peak | step delay med / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Z-score | 0.706 | 0.306 | 0.267 | 0.672 | 0.689 | 0.350 | 0.683 | 0.457 | 0.580 | 0.664 | 0.391 | 0 / 0 |
| HW + threshold | 0.594 | 0.533 | 0.478 | 0.539 | 0.478 | 0.210 | 0.787 | 0.500 | 0.547 | 0.578 | 0.471 | 0 / 0 |
| Vanilla ADWIN | 0.617 | 0.544 | 0.489 | 0.444 | 0.517 | 0.293 | 0.713 | 0.323 | 0.693 | 0.578 | 0.467 | 15 / 30 |
| SA-ADWIN | 0.617 | 0.467 | 0.422 | 0.489 | 0.539 | 0.283 | 0.700 | 0.320 | 0.670 | 0.516 | **0.498** | 15 / 25 |

- **Rush hour, the case the project is about:** SA-ADWIN has the highest peak recall of the four
  (0.498), Z-score the lowest (0.391). Off-peak, Z-score is best.
- **Z-score's lead comes from sudden drops.** It catches 31% of ramps and 27% of queues, against
  45-53% for the others. This confirms threat 1 in section 8.
- **G3 met on validation:** SA-ADWIN's median delay on sudden drops equals Vanilla's (15 min).
- **F9 confirmed on data:** both ADWINs catch about 32% of 15-min incidents, HW + threshold 50%.
- At the 0.5 false-alert budget, SA-ADWIN beats Vanilla ADWIN on every shape, severity and duration
  (all in `breakdown_fa_budget.csv`).

**E9 detail.** `python -m sa_adwin.eval.profile`, station 400001, validation week replayed 1x, 2x
and 4x (2,016 to 8,064 records), frozen settings, run twice. Memory is what the detector holds after
the stream, after one warm-up run (the first version counted start-up allocations; fixed).

| Method | KB held 1x / 2x / 4x | Records per second, one core (lower of 2 runs) |
|---|---|---|
| Z-score | 1.55 / 1.55 / 1.54 | 554,000 |
| HW + threshold | 17.6 / 17.6 / 17.5 | 617,000 |
| Vanilla ADWIN | 1.40 / 1.37 / 1.34 | 237,000 |
| SA-ADWIN | 4.8 / 4.6-4.7 / 4.7 | 426,000 |

Live data needs 1 record per 5 min per sensor, so one core could serve over 70 million sensors at
the slowest rate. tracemalloc sees Python allocations only; River's compiled code may hold more.

**v2 plan (F13), committed before running.** After E7-E8 we audited the evaluation for bias and
changed methods symmetrically. What changes and why it is fair:

| Change | Applies to | Why |
|---|---|---|
| Scaling clips calibration tails at quantile q (grid 0-0.1; q = 0 is v1) | Both ADWINs (SA inherits Vanilla's q) | Min-max bounds include real incidents and squash drops |
| Residual spread per hour of day (option) | Both HW methods | Rush-hour residuals vary more than night ones |
| alpha up to 0.3; m 288 or 2016 | Both HW methods | v1 winner sat at the grid edge |
| More windows (7) and sd floors (4) | Z-score | Equal budget: 28 settings for every method |
| Recall with abrupt and gradual incidents weighted 50/50 | Reporting, all methods | Pooled recall weights abrupt shapes 3:2 |

Unchanged: rule F12 (primary ranking still on pooled recall), knobs, data, seeds, test weeks.
Check before running: v2 code with v1 settings reproduces all 64 E7 rows and both E8 tables
exactly. That check caught a bug (missing calibration readings broke the new Vanilla scaling), fixed
and tested.

| E10 | 11-29 | v2 retuning (F13), same rule F12 | Tables below; settings in `configs/tuned.yaml` (v1 kept as `configs/tuned_v1.yaml`) | SA-ADWIN improved most: 79% fewer false alerts than Vanilla at target recall. HW + threshold now best overall | preliminary (validation) |

**E10 detail.** Commit bb25059, `run_experiment.py --tune`, then `--settings` for each file.
Validation, seeds 101-105, 900 incidents. Balanced = recall with abrupt and gradual incidents 50/50.

| Method | pAUC v1 -> v2 | v2 setting | Changed? |
|---|---|---|---|
| Z-score | 0.638 -> 0.650 | window 9, sd floor 0.5 | small gain |
| HW + threshold | 0.577 -> **0.672** | m 2016, alpha 0.3 (grid edge), per-hour spread | large gain |
| Vanilla ADWIN | 0.166 -> 0.166 | same as v1 (tail clipping not chosen) | none |
| SA-ADWIN | 0.351 -> **0.566** | m 288, alpha 0.3 (grid edge), per-hour spread | largest gain |

At the matched-recall points (target R* = 0.522, Vanilla's best F1, unchanged):

| Method | v1 recall / balanced / FA / delay | v2 recall / balanced / FA / delay |
|---|---|---|
| Vanilla ADWIN | 0.522 / 0.521 / 0.931 / 20 | 0.522 / 0.521 / 0.931 / 20 |
| SA-ADWIN | 0.507 / 0.496 / 0.741 / 20, misses R* | **0.529 / 0.531 / 0.198 / 20**, reaches R* |
| HW + threshold | 0.524 / 0.521 / 0.269 / 0 | 0.552 / 0.545 / **0.065** / 0 |
| Z-score | 0.528 / 0.488 / 0.110 / 0 | 0.560 / 0.520 / 0.145 / 0 |

At the 0.5 false-alert budget (v2): HW + threshold 0.736 recall, Z-score 0.710, SA-ADWIN 0.641,
Vanilla 0.071.

Reading E10:
- **G1 and G2 now met on validation:** SA-ADWIN raises 79% fewer false alerts than Vanilla ADWIN
  (0.198 vs 0.931) at higher recall (0.529 vs 0.522).
- **G3 now fails at the matched point:** median delay on sudden drops is 20 min vs Vanilla's 15
  (+33%, limit 20%). At the budget point SA-ADWIN's is 15.
- **Balanced recall:** SA-ADWIN (0.531) is above Z-score (0.520) but below HW + threshold (0.545).
  SA-ADWIN catches the most growing-queue incidents of all four (0.539).
- **Rush hour:** v1's SA-ADWIN lead at peak is gone (v2 peak recall: Vanilla 0.467, HW 0.438,
  Z-score 0.420, SA-ADWIN 0.411).
- **HW + threshold is now the best method** on false alerts and balanced recall. The per-hour spread
  drives most of the gain for both Holt-Winters methods.
- **Grid edges again:** both HW methods chose alpha 0.3, the largest tried. With alpha 0.3, HW adapts
  within about 15 min, so it acts more like a local-level tracker than a seasonal model. The paper
  cannot claim a seasonal effect without the ablation (open question 8).
- **Overfitting risk:** 28 settings were tried per method on one validation week. Only the test
  weeks can confirm these gains.

**E11 plan (ablation), committed before running.** Question: what causes SA-ADWIN's v2 gain, and
what limits it? Each variant changes one thing in a frozen v2 setting (`ablations:` in
`configs/base.yaml`, 21 variants), validation week, seeds 101-105, full knob sweep. Reported: pAUC and
the fewest false alerts at the frozen target recall 0.522. The ablation never selects or changes
settings; alpha 0.5 and 0.7 lie beyond the tuning grid and are diagnostic only. The three base rows
must reproduce E10 (pAUC 0.566, 0.672, 0.166).

| E11 | 11-29 | What causes SA-ADWIN's v2 gain? | Table below; base rows reproduce E10 exactly | Per-hour spread, robust update and checking every reading matter most; the daily pattern helps modestly; alpha 0.3 is a true optimum | preliminary (validation) |

**E11 detail.** Commit 004a8ff, `run_experiment.py --ablate --settings configs/tuned.yaml`.
FA = fewest false alerts per station-day reaching recall 0.522 (or "misses" if none does).

| Variant (one change) | SA-ADWIN pAUC | FA at target | HW + threshold pAUC | FA at target |
|---|---|---|---|---|
| **v2 as tuned** | **0.566** | **0.198** | **0.672** | **0.065** |
| One spread for all hours | 0.373 | misses | 0.578 | 0.216 |
| Robust update off | 0.381 | misses | 0.673 | 0.060 |
| No daily pattern (level only) | 0.528 | 0.313 | 0.659 | 0.106 |
| Weekly pattern instead of daily (SA) / daily instead of weekly (HW) | 0.490 | 0.231 | 0.659 | 0.108 |
| alpha 0.001 (slow, purely seasonal) | 0.277 | 0.880 | 0.632 | 0.114 |
| alpha 0.02 / 0.1 | 0.239 / 0.478 | 1.088 / 0.398 | | |
| alpha 0.5 / 0.7 (beyond grid, diagnostic) | 0.506 / 0.460 | 0.231 / misses | 0.680 | 0.065 |
| ADWIN checks every 32 readings | 0.122 | misses | | |
| 5% tail clipping | 0.297 | 1.155 | | |

Vanilla ADWIN checking every 32 readings: pAUC 0.166 -> 0.047, misses target.

Reading E11 (one change at a time; interactions not tested):
- **Per-hour spread is the largest single factor** for both HW methods. Without it SA-ADWIN drops
  from 0.566 to 0.373.
- **The robust update matters for SA-ADWIN** (0.381 without), not for HW + threshold.
- **Checking every reading (F1) is essential:** with clock 32 both ADWINs collapse.
- **The daily pattern helps, modestly:** removing it raises SA-ADWIN's false alerts at target by
  58% (0.198 -> 0.313). A weekly pattern is worse than daily, likely because two calibration weeks
  give only 2 readings per weekly slot. The paper can claim a seasonal contribution, but not as the
  main one.
- **alpha 0.3 is a real optimum for SA-ADWIN** (0.5 and 0.7 are worse), so the grid-edge worry is
  resolved for it. For HW + threshold, 0.5 is marginally better (0.680 vs 0.672): unresolved, small.
- **F8 revisited:** a slow, purely seasonal Holt-Winters (alpha 0.001) gives 4.4x more false alerts
  than alpha 0.3. Fast level tracking plus the daily pattern works best.
- Tail clipping hurts SA-ADWIN, consistent with tuning not choosing it.

**v3 plan (F14), committed before running: the last round of changes before the test run.**

| Change | Applies to | Why |
|---|---|---|
| Separate spreads for weekday and weekend hours (option) | Both HW methods | Extends the largest lever (E11); weekends have no rush hour |
| Robust-update strictness k in {2, 3, 4} | Both HW methods | Mattered for SA-ADWIN (E11), only k = 3 tried |
| Median-based centre and spread (option) | Z-score | Its counterpart of the robust update |
| Grace period back in the grid | Vanilla ADWIN (SA inherits) | Equal 36-setting budget |
| Hybrid: immediate alert below -fast_z spreads | Separate variant `sa_adwin_fast` | Targets G3 (sudden-drop delay); reported apart from the four methods |

Grids narrowed using v2 and E11 results (alpha 0.2-0.5, per-hour spread on), the same way for both
HW methods. Check before running: v3 code with v2 settings reproduces all 82 output lines of v2.
After v3, no method changes until the test run.

| E12 | 11-29 | v3, the final round (F14) | Tables below; `configs/tuned.yaml` (v2 kept as `tuned_v2.yaml`) | Small gains for SA-ADWIN and HW + threshold; the hybrid meets G3 with 91% fewer false alerts than Vanilla | preliminary (validation) |

**E12 detail.** Commit 6df956b, `--tune` then `--settings configs/tuned.yaml`. Validation, seeds
101-105, 900 incidents. Run time 65 min: SA-ADWIN's first seed took 35 min (normally about 2) because
the computer ran out of memory (0.2 of 7.7 GB free); timing every SA-ADWIN setting on all 30
sensors found nothing slow, and later seeds took about 2 min each. Results are unaffected.

| Method | pAUC v2 -> v3 | v3 setting |
|---|---|---|
| Z-score | 0.650 -> 0.650 | v2's (window 9, mean); median option not chosen |
| HW + threshold | 0.672 -> 0.685 | m 2016, alpha 0.5 (grid edge), k 3, weekday/weekend spreads |
| Vanilla ADWIN | 0.166 -> 0.166 | unchanged |
| SA-ADWIN | 0.566 -> 0.582 | m 288, alpha 0.3, k 2 (grid edge), one spread per hour (no day type) |
| SA-ADWIN fast (hybrid) | - -> 0.627 | SA-ADWIN v3 + instant alert below -14 spreads (grid edge) |

At the matched-recall points (target 0.522):

| Method | Recall | Balanced | FA | Delay median | Sudden-drop delay median / p90 | Peak recall |
|---|---|---|---|---|---|---|
| Vanilla ADWIN | 0.522 | 0.521 | 0.931 | 20 | 15 / 30 | 0.467 |
| SA-ADWIN | 0.539 | 0.538 | 0.185 | 25 | 25 / 30 | 0.424 |
| SA-ADWIN fast | 0.528 | 0.529 | **0.087** | 0 | **0 / 0** | 0.391 |
| HW + threshold | 0.584 | 0.572 | 0.084 | 0 | 0 / 0 | 0.436 |
| Z-score | 0.560 | 0.520 | 0.145 | 0 | 0 / 0 | 0.420 |

At the 0.5 false-alert budget: HW + threshold 0.767, Z-score 0.710, SA-ADWIN fast 0.693,
SA-ADWIN 0.672, Vanilla 0.071.

Reading E12:
- **SA-ADWIN vs Vanilla ADWIN:** 80% fewer false alerts (0.185 vs 0.931) at higher recall. G1, G2
  met. **G3 fails more clearly:** sudden-drop delay 25 vs 15 min.
- **The hybrid meets G1, G2 and G3:** 91% fewer false alerts than Vanilla, recall 0.528, sudden
  drops alerted at once. It is a separate variant, not the SA-ADWIN of the hypothesis.
- **HW + threshold remains best** on balanced recall (0.572) and level with the hybrid on false alerts.
- **Rush hour:** Vanilla ADWIN keeps the highest peak recall (0.467), at 5-11x the false alerts.
- **Grid edges again:** HW alpha 0.5, SA-ADWIN k 2, hybrid fast_z 14. By F14 there are no further
  rounds; this is a stated limitation.
- **Three rounds of development on one validation week.** Only the test weeks can show which gains
  are real.

**E13 declaration (test run), committed 2026-12-05 before running.**
- One run on the test weeks 4-6, seeds 201-205, 30 sensors, with the frozen `configs/tuned.yaml` (v3)
  and its operating points. Clean week 3 is replayed, unscored, before scoring (warm-up).
- The result is reported whatever it shows. No method, setting or operating point changes after it.
- Team sign-off was not obtained before this run (owner's decision, 2026-12-05; submission Dec 8).
- If a newer dataset is added later, it is reported as a separate replication next to this result,
  never in place of it.

| E13 | 12-05 | One-time test run (declared above) | Tables below | Main hypothesis holds on unseen weeks; HW + threshold overfit most; no CIs yet | **test result, frozen settings** |

**E13 detail.** Commit 864eac0, `python scripts/run_experiment.py --split test --settings
configs/tuned.yaml`, 10:45-10:50 on 2026-12-05. Weeks 4-6, seeds 201-205, 30 sensors, 2,700
incidents, about 3,150 station-days. Run once; nothing changed afterwards.

At the frozen matched-recall points (validation target 0.522):

| Method | Recall | Balanced | Precision | FA (val -> test) | Delay med | Sudden-drop delay med / p90 | Peak recall |
|---|---|---|---|---|---|---|---|
| Vanilla ADWIN | 0.532 | 0.525 | 0.315 | 0.931 -> 0.993 | 20 | 15 / 30 | 0.484 |
| SA-ADWIN | 0.564 | 0.564 | 0.640 | 0.185 -> 0.272 | 25 | 20 / 30 | 0.447 |
| SA-ADWIN fast (hybrid) | 0.539 | 0.533 | 0.844 | 0.087 -> **0.128** | 0 | 0 / 0 | 0.414 |
| HW + threshold | **0.601** | **0.586** | 0.800 | 0.084 -> 0.174 | 0 | 0 / 0 | 0.434 |
| Z-score | 0.554 | 0.509 | 0.746 | 0.145 -> 0.161 | 0 | 0 / 0 | 0.415 |

At the frozen 0.5-budget points: HW + threshold 0.777 recall at 0.734 FA, Z-score 0.723 at 0.606,
hybrid 0.706 at 0.578, SA-ADWIN 0.679 at 0.517, Vanilla 0.078 at 0.460. Every method except Vanilla
exceeded the 0.5 budget on test weeks.

Against the goals (test):
- **G1 met:** SA-ADWIN 0.272 vs Vanilla 0.993 false alerts per station-day, 73% fewer.
- **G2 met:** SA-ADWIN recall 0.564 vs 0.532 (+3.2 points).
- **G3 not met:** sudden-drop delay 20 vs 15 min (+33%, limit 20%). The hybrid meets it (0 min).
- G4 and G5 were measured on validation (E9); they do not depend on the weeks scored.

Reading E13:
- **The main hypothesis holds on unseen weeks:** removing the expected pattern before ADWIN cuts
  false alerts by 73% at higher recall and doubles precision (0.640 vs 0.315).
- **Every tuned method raised more false alerts on test than on validation.** HW + threshold most
  (x2.1), SA-ADWIN and the hybrid x1.5, Z-score x1.1, Vanilla x1.07: the cost of three development
  rounds on one week, largest for the most-tuned method.
- **Among the simpler methods the order changed:** the hybrid has the fewest false alerts (0.128),
  then Z-score (0.161) and HW + threshold (0.174); HW + threshold keeps the best recall. These gaps
  are small; without confidence intervals they are not established.
- **Rush hour:** Vanilla keeps the highest peak recall (0.484) at 3.7x SA-ADWIN's false alerts.
- **Gradual incidents:** SA-ADWIN catches the most growing queues (0.548); Z-score the fewest (0.280).
- Still to do: confidence intervals and the per-sensor Wilcoxon test (section 5).

**E14 declaration (statistics), committed before running.** On the E13 test output, at the frozen
matched-recall points. Unit: sensor (30), counts summed over the 5 seeds first. Paired Wilcoxon
signed-rank over sensors on per-sensor recall and false alerts per day; 95% intervals by resampling
sensors (10,000 resamples, seed 0). Primary (the hypothesis): SA-ADWIN vs Vanilla ADWIN, alpha 0.05.
Secondary, Holm-corrected: SA-ADWIN vs HW + threshold, vs Z-score; hybrid vs Vanilla, vs SA-ADWIN;
HW + threshold vs Z-score. Code: `python -m sa_adwin.eval.stats`.

| E14 | 12-05 | Which test differences are real? | Tables below | Hypothesis confirmed: false-alert cut significant on all 30 sensors, recall no worse (non-inferior at 5 points). SA-ADWIN significantly worse than Z-score and HW + threshold on false alerts | **test result** |

**E14 detail.** Commit 5ff567a, `python -m sa_adwin.eval.stats --split test`. 30 sensors, seeds
summed per sensor, 95% intervals from 10,000 sensor resamples.

| Method | Recall [95% CI] | False alerts per sensor-day [95% CI] | Precision |
|---|---|---|---|
| Vanilla ADWIN | 0.532 [0.481, 0.587] | 0.993 [0.891, 1.098] | 0.315 |
| SA-ADWIN | 0.564 [0.506, 0.625] | 0.272 [0.213, 0.341] | 0.640 |
| SA-ADWIN fast | 0.539 [0.478, 0.600] | 0.128 [0.063, 0.223] | 0.844 |
| HW + threshold | 0.601 [0.543, 0.661] | 0.174 [0.080, 0.322] | 0.800 |
| Z-score | 0.554 [0.516, 0.592] | 0.161 [0.097, 0.248] | 0.746 |

| Comparison | Metric | Difference [95% CI] | Sensors favouring first | p (Holm) |
|---|---|---|---|---|
| **SA-ADWIN vs Vanilla (primary)** | False alerts | **-0.721 [-0.835, -0.607]** | **30 / 30** | **< 0.0001** |
| **SA-ADWIN vs Vanilla (primary)** | Recall | +0.032 [-0.010, +0.072] | 17 / 30 | 0.107 |
| SA-ADWIN vs HW + threshold | False alerts | +0.098 [-0.032, +0.206] | 8 / 30 | 0.018 |
| SA-ADWIN vs HW + threshold | Recall | -0.037 [-0.077, +0.001] | 10 / 30 | 0.42 |
| SA-ADWIN vs Z-score | False alerts | +0.111 [+0.034, +0.196] | 6 / 30 | 0.018 |
| SA-ADWIN vs Z-score | Recall | +0.010 [-0.028, +0.051] | 13 / 30 | 1.0 |
| Hybrid vs Vanilla | False alerts | -0.865 [-0.997, -0.719] | 29 / 30 | < 0.0001 |
| Hybrid vs Vanilla | Recall | +0.006 [-0.034, +0.047] | 17 / 30 | 1.0 |
| Hybrid vs SA-ADWIN | False alerts | -0.144 [-0.222, -0.062] | 26 / 30 | 0.003 |
| Hybrid vs SA-ADWIN | Recall | -0.026 [-0.053, +0.004] | 9 / 30 | 0.28 |
| HW + threshold vs Z-score | False alerts | +0.013 [-0.048, +0.088] | 17 / 30 | 1.0 |
| HW + threshold vs Z-score | Recall | +0.047 [+0.014, +0.082] | 19 / 30 | 0.086 |

Reading E14:
- **Hypothesis confirmed on test:** SA-ADWIN has fewer false alerts than Vanilla ADWIN on every one
  of the 30 sensors. Recall is not significantly different; its interval's lower end (-1.0 point) is
  well inside G2's 5-point margin, so "without losing incidents" holds.
- **SA-ADWIN is significantly worse than both simple baselines on false alerts** (Holm p = 0.018
  each), with no significant recall difference. For SA-ADWIN vs HW + threshold the pooled interval
  crosses zero while the sensor-level test is significant: HW + threshold has a few sensors with
  many false alerts but is better on most sensors.
- **The hybrid improves on SA-ADWIN** (fewer false alerts on 26 of 30 sensors, p = 0.003) at
  similar recall.
- HW + threshold vs Z-score: no significant difference after correction.

**Study 2 declaration (F15), committed 2026-12-05 before the new data was loaded.**
Data: Mendeley "Traffic and Weather Datasets" (DOI 10.17632/2vgbsysz29.1, CC BY 4.0), file
`traffic_speed_PeMSD4.csv` (2,086,525,571 bytes, SHA-256 ed896b55...), PeMS District 4 speed, 2022,
5-min, 4,021 sensors. Preview of the first rows: speeds 47-79 mph, no zeros or blanks, which suggests
PeMS-estimated values are included and cannot be separated (no "% observed" field).
Plan, fixed now: `configs/study2.yaml`; QC as Study 1; 30 sensors by seeded random sample; 8 weeks
(calibration 1-3, validation 4, test 5-8); 50/50 abrupt/gradual incidents; seeds 301-305 and
401-405; one tuning round with the v3 grids and rule F12 into `configs/tuned_study2.yaml`; one test
run; E14 statistics; results reported per sensor type (congested vs quiet) as well as overall.
Every result is reported whatever it shows, next to Study 1.

| E15 | 12-05 | Study 2 data: is it sound, and how does it differ from Study 1? | File verified (size and SHA-256 match Mendeley); table below | Usable. Study 1's sensors were unusually congested; Study 2's random sample is close to the network mix | preliminary (no detector run yet) |

**E15 detail.** `python scripts/prepare_data.py --config configs/study2.yaml` (40 s): 4,021/4,021
sensors pass QC with **no missing value at all**, so PeMS-estimated readings are included and cannot be
separated. Readings inside a >= 30-min run of one identical value (a sign of estimation): median
0.2% per sensor, worst sensor 16.2% (Study 1: 0.0%, worst 8.5%). Congestion, Study 1 definition
(section 2, weekday calibration data):

| | Congested (dip > 15%) | Median dip |
|---|---|---|
| Study 1, lowest 30 IDs | 21 / 30 (70%) | 0.37 |
| Study 2, random 30 (seed 2022) | 11 / 30 (37%) | 0.13 |
| All 4,021 D4 sensors, 2022 | 957 (24%) | 0.10 |

Study 1's selection over-represented congested sensors, where SA-ADWIN's idea should matter most.
Study 2 follows its declared random sample; results are also reported for the 11 congested and 19
quiet sensors separately (list in `data/processed_study2/sensor_types.csv`, by this definition; a
first check with a pooled-peak definition gave 2 congested and is not used). Incidents: 180 per
validation seed and 720 per test seed, exactly 50% abrupt and 50% in rush hour.

Two Study 2 tuning starts on 2026-12-05 produced no output: the first used a Python without pandas
and failed on import; the second was stopped by the owner before any result was written. The one
declared tuning round is therefore still unused.

**E16 declaration (transfer test, F16), committed 2026-12-05 before running.**
- Command: `python scripts/run_experiment.py --config configs/study2_transfer.yaml --split test
  --settings configs/tuned.yaml`, then `python -m sa_adwin.eval.stats --config
  configs/study2_transfer.yaml --settings configs/tuned.yaml`.
- Study 1's frozen v3 settings and operating points (target recall 0.522), unchanged. Study 2 test
  weeks 5-8, seeds 401-405, 30 sensors, 3,600 incidents. One run, reported whatever it shows.
- Read next to E13 (Study 1 test), also for the 11 congested and 19 quiet sensors.
- Not a Study 2 result: Study 2 is still tuned once on week 4 by rule F12, as declared in F15.

| E16 | 12-05 | Do Study 1's frozen settings transfer to Study 2's test weeks? (F16) | Tables below; `runs/study2_transfer/test/` | Yes for the main hypothesis: SA-ADWIN cuts false alerts 74% vs Vanilla at higher recall, as in E13. SA-ADWIN is no longer worse than the simple baselines | **transfer result, frozen Study 1 settings** |

**E16 detail.** Commit 74fa457, the two commands in the declaration, run once on 2026-12-05. Study 2
weeks 5-8, seeds 401-405, 30 sensors, 3,600 incidents (50% abrupt, 50% rush hour). Nothing changed
afterwards. Intervals: bootstrap over sensors, seeds summed per sensor (E14).

At Study 1's frozen matched-recall points (Study 1 target 0.522), next to E13:

| Method | Recall (E13 -> E16) | Precision | FA (E13 -> E16) [95% CI] | Sudden-drop delay med / p90 | Peak recall |
|---|---|---|---|---|---|
| Vanilla ADWIN | 0.532 -> 0.568 | 0.318 | 0.993 -> 1.046 [0.904, 1.195] | 15 / 35 | 0.522 |
| SA-ADWIN | 0.564 -> 0.603 | 0.655 | 0.272 -> 0.272 [0.182, 0.371] | 20 / 30 | **0.543** |
| SA-ADWIN fast (hybrid) | 0.539 -> 0.535 | 0.809 | 0.128 -> **0.166** [0.097, 0.261] | 0 / 0 | 0.456 |
| HW + threshold | 0.601 -> **0.626** | 0.752 | 0.174 -> 0.251 [0.125, 0.419] | 0 / 0 | 0.502 |
| Z-score | 0.554 -> 0.542 | 0.733 | 0.161 -> 0.170 [0.107, 0.238] | 0 / 0 | 0.449 |

Recall on the gradual shapes (queue / ramp): SA-ADWIN 0.568 / 0.607, Vanilla 0.517 / 0.579,
HW + threshold 0.468 / 0.592, hybrid 0.468 / 0.547, Z-score 0.300 / 0.329.

At Study 1's frozen 0.5-budget points: HW + threshold 0.832 recall at 0.869 FA, hybrid 0.754 at
0.541, Z-score 0.740 at 0.656, SA-ADWIN 0.730 at 0.475, Vanilla 0.094 at 0.417. Only SA-ADWIN and
Vanilla stayed within the budget.

Paired tests over sensors (Holm-corrected for the secondary comparisons):

| Comparison | Recall diff [95% CI], p | FA diff [95% CI], p | Sensors where first is better (FA) |
|---|---|---|---|
| SA-ADWIN vs Vanilla (primary) | +0.034 [-0.002, 0.072], 0.110 | **-0.774 [-0.907, -0.647], < 0.001** | 30 / 30 |
| SA-ADWIN vs HW + threshold | -0.023 [-0.071, 0.023], 1.000 | +0.021 [-0.151, 0.171], 1.000 | 13 / 30 |
| SA-ADWIN vs Z-score | +0.060 [0.018, 0.103], 0.099 | +0.103 [-0.024, 0.235], 0.768 | 11 / 30 |
| Hybrid vs SA-ADWIN | -0.068 [-0.112, -0.020], 0.099 | **-0.107 [-0.206, 0.002], 0.037** | 22 / 30 |
| HW + threshold vs Z-score | **+0.083 [0.043, 0.122], 0.005** | +0.081 [-0.040, 0.240], 1.000 | 12 / 30 |

Against the goals (transfer):
- **G1 met:** SA-ADWIN 0.272 vs Vanilla 1.046 false alerts per station-day, 74% fewer, fewer on
  all 30 sensors.
- **G2 met:** SA-ADWIN recall 0.603 vs 0.568 (+3.4 points, not significant).
- **G3 not met:** sudden-drop delay 20 vs 15 min (+33%), as in E13. The hybrid alerts at once.

Reading E16:
- **The main hypothesis transfers.** On newer data (2022), another district and a random sensor
  sample, with no retuning, removing the expected pattern before ADWIN still cuts false alerts by
  about three quarters at higher recall. SA-ADWIN's false-alert rate is the same as in E13 (0.272).
- **SA-ADWIN is no longer significantly worse than the simple baselines on false alerts** (E14:
  Holm p = 0.018 vs both; here p = 1.000 and 0.768). Possible reasons, not tested: half the
  incidents are gradual (Z-score detects 30-33% of queue and ramp incidents, SA-ADWIN 57-61%), and
  HW + threshold's false alerts rose 44% on the new data.
- **SA-ADWIN has the highest rush-hour recall** (0.543); in E13 Vanilla did.
- **The hybrid has the fewest false alerts again**, significantly fewer than SA-ADWIN, but loses
  6.8 recall points.
- **HW + threshold keeps the highest recall**; it is significantly above Z-score on recall.
- These are Study 1's operating points, not points chosen for this data. Study 2's own tuning
  (F15) is the fair test of each method on 2022 data.
- Split into the 11 congested and 19 quiet sensors: see "E16 and E18 by sensor type" after E18.

| E17 | 12-05 | Study 2's one tuning round (F15) | Tables below; `configs/tuned_study2.yaml` | SA-ADWIN 87% fewer false alerts than Vanilla at equal recall on week 4; HW + threshold best; G3 still fails | preliminary (validation) |

**E17 detail.** Commit 9bab4af, `python scripts/run_experiment.py --config configs/study2.yaml
--tune` (25 min), then `--settings configs/tuned_study2.yaml` for the points. Validation week 4,
seeds 301-305, 30 sensors, 900 incidents. v3 grids and rule F12 unchanged; one round, no method
changes. Settings frozen in `configs/tuned_study2.yaml` from here.

| Method | pAUC (Study 1 E12 -> Study 2) | Study 2 setting |
|---|---|---|
| Z-score | 0.650 -> 0.604 | window 36 (grid edge), min_sd 1.0 (grid edge), mean |
| HW + threshold | 0.685 -> **0.680** | m 2016, alpha 0.3, k 4 (grid edge), one spread per hour |
| Vanilla ADWIN | 0.166 -> 0.143 | max_buckets 5 (grid edge) |
| SA-ADWIN | 0.582 -> 0.607 | m 2016 (Study 1: 288), alpha 0.3, k 2 (grid edge), weekday/weekend spreads per hour |
| SA-ADWIN fast (hybrid) | 0.627 -> 0.609 | SA-ADWIN setting + instant alert below -14 spreads (grid edge) |

At the matched-recall points (target 0.521):

| Method | Recall | Precision | FA | Sudden-drop delay median / p90 | Peak recall |
|---|---|---|---|---|---|
| Vanilla ADWIN | 0.521 | 0.294 | 1.073 | 15 / 30 | 0.478 |
| SA-ADWIN | 0.527 | 0.769 | 0.135 | 20 / 25.5 | 0.393 |
| SA-ADWIN fast | 0.529 | 0.811 | 0.158 | 0 / 25 | 0.396 |
| HW + threshold | **0.569** | **0.852** | **0.120** | 0 / 0 | **0.491** |
| Z-score | 0.531 | 0.690 | 0.205 | 0 / 0 | 0.409 |

At the 0.5 false-alert budget: HW + threshold 0.782 recall at 0.470 FA, hybrid 0.701 at 0.308,
SA-ADWIN 0.673 at 0.254, Z-score 0.669 at 0.455, Vanilla 0.130 at 0.490.

Reading E17:
- **SA-ADWIN vs Vanilla ADWIN:** 87% fewer false alerts (0.135 vs 1.073) at equal recall. G1, G2
  met on validation. **G3 fails as in Study 1:** sudden-drop delay 20 vs 15 min.
- **SA-ADWIN now has fewer false alerts than Z-score** (0.135 vs 0.205) at the same recall; in
  Study 1's validation (E12) it had more (0.185 vs 0.145).
- **HW + threshold is best again** on recall, precision and false alerts.
- **Rush hour:** HW + threshold and Vanilla have the highest peak recall; SA-ADWIN and the hybrid
  the lowest.
- **Five settings at grid edges.** With one round by declaration (F15), this is a stated limitation.
- Only the one test run (weeks 5-8) can confirm any of this.

**E18 declaration (Study 2 test run, F15), committed 2026-12-05 before running.**
- Command: `python scripts/run_experiment.py --config configs/study2.yaml --split test --settings
  configs/tuned_study2.yaml`, then `python -m sa_adwin.eval.stats --config configs/study2.yaml
  --settings configs/tuned_study2.yaml`.
- One run on Study 2 test weeks 5-8, seeds 401-405, 30 sensors, 3,600 incidents, with the frozen
  `configs/tuned_study2.yaml` (E17) and its operating points. Clean week 4 is replayed, unscored,
  before scoring (warm-up), as in E13.
- Reported whatever it shows, next to E13 (Study 1) and E16 (transfer), overall and for the 11
  congested and 19 quiet sensors. No method, setting or operating point changes after it.
- Goals G1-G3 are checked as in E13; same E14 statistics, primary and secondary comparisons.
- Known before running: the fuller data check (timestamps, outliers, flat runs per sensor,
  injected vs clean files) was not completed; QC (E15) passed. Team sign-off on injection plots
  was not obtained (owner's decision, as for E13).

| E18 | 12-05 | Study 2 one-time test run (declared above) | Tables below; `runs/study2/test/` | Main hypothesis replicates: SA-ADWIN 74% fewer false alerts than Vanilla at equal recall, as in Study 1. SA-ADWIN not significantly different from the simple baselines. G3 fails | **Study 2 test result, frozen settings** |

**E18 detail.** Commit b29e8b6 (pushed before running), the two commands in the declaration, run
once on 2026-12-05. Weeks 5-8, seeds 401-405, 30 sensors, 3,600 incidents. Nothing changed
afterwards. Intervals: bootstrap over sensors, seeds summed per sensor (E14).

At the frozen matched-recall points (Study 2 validation target 0.521):

| Method | Recall | Precision | FA (val -> test) [95% CI] | Sudden-drop delay med / p90 | Peak recall |
|---|---|---|---|---|---|
| Vanilla ADWIN | 0.556 | 0.318 | 1.073 -> 1.021 [0.884, 1.165] | 15 / 35 | **0.515** |
| SA-ADWIN | 0.543 | 0.640 | 0.135 -> 0.262 [0.151, 0.387] | 25 / 30 | 0.434 |
| SA-ADWIN fast (hybrid) | 0.552 | 0.690 | 0.158 -> 0.318 [0.176, 0.488] | 0 / 30 | 0.421 |
| HW + threshold | **0.584** | **0.794** | 0.120 -> **0.185** [0.086, 0.313] | 0 / 0 | 0.502 |
| Z-score | 0.571 | 0.711 | 0.205 -> 0.199 [0.141, 0.261] | 0 / 0 | 0.459 |

Recall on the gradual shapes (queue / ramp): Vanilla 0.502 / 0.577, SA-ADWIN 0.496 / 0.572, hybrid
0.510 / 0.551, HW + threshold 0.436 / 0.561, Z-score 0.323 / 0.500.

At the frozen 0.5-budget points: HW + threshold 0.792 recall at 0.532 FA (over budget), Z-score
0.709 at 0.374, hybrid 0.706 at 0.487, SA-ADWIN 0.681 at 0.396, Vanilla 0.142 at 0.488.

Paired tests over sensors (Holm-corrected for the secondary comparisons):

| Comparison | Recall diff [95% CI], p | FA diff [95% CI], p | Sensors where first is better (FA) |
|---|---|---|---|
| SA-ADWIN vs Vanilla (primary) | -0.013 [-0.058, 0.030], 0.627 | **-0.759 [-0.899, -0.632], < 0.001** | 30 / 30 |
| SA-ADWIN vs HW + threshold | -0.041 [-0.075, -0.008], 0.370 | +0.078 [-0.059, 0.223], 1.000 | 15 / 30 |
| SA-ADWIN vs Z-score | -0.028 [-0.070, 0.012], 1.000 | +0.063 [-0.079, 0.225], 1.000 | 17 / 30 |
| Hybrid vs Vanilla | -0.004 [-0.064, 0.057], 1.000 | **-0.703 [-0.867, -0.537], < 0.001** | 29 / 30 |
| Hybrid vs SA-ADWIN | +0.009 [-0.023, 0.043], 1.000 | +0.056 [-0.011, 0.145], 1.000 | 14 / 30 |
| HW + threshold vs Z-score | +0.013 [-0.031, 0.056], 1.000 | -0.015 [-0.122, 0.121], 0.144 | 19 / 30 |

Against the goals (Study 2 test):
- **G1 met:** SA-ADWIN 0.262 vs Vanilla 1.021 false alerts per station-day, 74% fewer, fewer on
  all 30 sensors.
- **G2 met:** SA-ADWIN recall 0.543 vs 0.556 (-1.3 points, inside the 5-point margin).
- **G3 not met:** sudden-drop delay 25 vs 15 min (+67%, limit 20%); worse than Study 1 (+33%).
  The hybrid alerts at once (median 0).

Reading E18, next to E13 (Study 1 test) and E16 (transfer):
- **The main hypothesis replicates.** On 2022 D4 data, a random sensor sample, half gradual
  incidents and one tuning round, SA-ADWIN again has about three quarters fewer false alerts than
  Vanilla ADWIN at equal recall. SA-ADWIN's false-alert rate is almost the same in all three test
  runs: 0.272 (E13), 0.272 (E16), 0.262 (E18).
- **SA-ADWIN is not significantly different from the simple baselines** on false alerts or recall
  after correction. In Study 1 (E14) it was significantly worse on false alerts (Holm p = 0.018).
- **The hybrid's advantage did not replicate:** 0.318 false alerts, more than SA-ADWIN (not
  significant). In Study 1 it had the fewest (0.128).
- **Validation to test:** SA-ADWIN and the hybrid doubled their false alerts (x1.9, x2.0), HW +
  threshold x1.5, Z-score and Vanilla unchanged. One tuning round did not prevent this; week 4
  alone appears to under-represent false alerts for the HW-based methods.
- **HW + threshold has the fewest false alerts and the highest recall** at the matched points, but
  exceeded the 0.5 budget at its budget point.
- **Rush hour:** Vanilla ADWIN keeps the highest peak recall (0.515), as in E13.

**E16 and E18 by sensor type** (declared in both). `python -m sa_adwin.eval.stats --config
configs/<study2_transfer|study2>.yaml --settings configs/<tuned|tuned_study2>.yaml --groups
data/processed_study2/sensor_types.csv`; each group resampled and Holm-corrected on its own.
The plain `stats` command still reproduces E18's output exactly. Same matched points as above.

| Sensors | Method | E16 recall / FA | E18 recall / FA |
|---|---|---|---|
| Congested (11) | Vanilla ADWIN | 0.424 / 1.342 | 0.414 / 1.298 |
| | SA-ADWIN | 0.417 / 0.269 | 0.374 / **0.190** |
| | Hybrid | 0.330 / 0.224 | 0.355 / 0.271 |
| | HW + threshold | 0.437 / 0.354 | 0.368 / 0.223 |
| | Z-score | 0.391 / 0.225 | 0.396 / 0.282 |
| Quiet (19) | Vanilla ADWIN | 0.652 / 0.874 | 0.638 / 0.861 |
| | SA-ADWIN | 0.710 / 0.274 | 0.640 / 0.304 |
| | Hybrid | 0.654 / 0.132 | 0.666 / 0.345 |
| | HW + threshold | 0.735 / 0.192 | 0.709 / 0.162 |
| | Z-score | 0.630 / 0.138 | 0.672 / **0.152** |

- **SA-ADWIN vs Vanilla holds in both groups and both runs:** fewer false alerts on every sensor
  (congested 11/11, quiet 19/19; p <= 0.001), recall not significantly different except E16
  quiet, where SA-ADWIN is higher (+5.8 points, p = 0.043).
- **On congested sensors SA-ADWIN has the fewest false alerts of all methods in E18** (0.190) and
  is close to the fewest in E16 (0.269). On quiet sensors the simple baselines have fewer. None
  of these false-alert differences with the baselines is significant (11 and 19 sensors; Holm
  p = 1.000).
- **Every method detects far fewer incidents on congested sensors** (recall 0.33-0.44 vs
  0.63-0.74): incidents on top of recurring congestion are the hard case for all of them.

**E19 declaration (Study 3, F17), committed 2026-12-05 before its data was prepared.**
- Data: same Mendeley file, weeks Jul 11 - Sep 4 2022 (calibration 1-3, validation 4, test 5-8),
  never used before. Same QC, sensor rule and seed (2022) as Study 2; groups from Study 2's
  `sensor_types.csv` (if the sample differs, that is reported and the split uses matching sensors).
  New seeds: validation 501-505, test 601-605. Same injector settings.
- Two arms, identical except v4's two fixed options on the Holt-Winters methods (F17):
  `configs/study3.yaml` (v3) and `configs/study3_v4.yaml` (v4). Each: `prepare_data` (shared
  data), `run_experiment --tune` once, `--settings` for the validation points, one `--split test`,
  then `stats` and `stats --groups data/processed_study2/sensor_types.csv`.
- Check: Z-score and Vanilla ADWIN must give identical results in both arms.
- **Question:** does v4 raise SA-ADWIN's rush-hour recall (and HW + threshold's) without more
  false alerts? Read at each arm's frozen matched-recall and 0.5-budget points, on test weeks:
  rush-hour recall, false alerts per station-day, sudden-drop delay; overall and by sensor type.
  Each arm also gets the E14 statistics. v4 vs v3 is compared descriptively (different runs).
- Expected, stated now: G3 (delay) still fails; v4 does not target it.
- Reported whatever it shows, next to E13, E16 and E18. No changes after the test runs.

**E19 amendment (F18), committed 2026-12-05 before the v5 arm was tuned and before any Study 3
test week was opened** (the v3 arm was tuning at the time; its data prepared: 4,021/4,021 sensors
pass QC, 30 used).
- Third arm `configs/study3_v5.yaml` = v4 + fixed SA-ADWIN scaling bounds [-6, 2] spreads. Same
  data, seeds, grids, rule F12, one tuning round, one test run, same statistics.
- **Question:** does v5 cut SA-ADWIN's sudden-drop delay (G3: within 20% of Vanilla) without
  more false alerts at matched recall? v5 vs v4 differs only in the bounds; v3 is also shown.
- Same no-overfitting rules: bounds fixed now, nothing tuned beyond the shared grids, test weeks
  run once per arm after all three tuned settings are committed.

| E19 | 12-05 | Study 3: v3, v4 (MAD + clip cap) and v5 (+ fixed scaling bounds), one tuning round and one test run each | Tables below; `runs/study3*/test/` | v5 SA-ADWIN has the fewest false alerts and highest precision of all methods, 83% fewer false alerts than Vanilla at higher recall. G3 still fails at the declared point. v4 alone hurt HW + threshold | **Study 3 test result, frozen settings** |

**E19 detail.** Tuned settings frozen in 126da39 (v3, v4) and ee518b2 (v5) before any test week
was opened; then `--split test`, `stats` and `stats --groups` per arm, once, 2026-12-05. Weeks 5-8
(Aug 8 - Sep 4 2022), seeds 601-605, 30 sensors, 3,600 incidents per arm. The v5 tuning was
stopped once by a low-memory shutdown and resumed from its save points (finished seeds reused).
Checks: Z-score and Vanilla ADWIN identical in all arms (validation and test); the split labels
all 30 sensors as 11 congested and 19 quiet, so the sample is Study 2's.

Validation (week 4, target recall 0.583), pAUC: SA-ADWIN v3 0.623, v4 0.551, **v5 0.738**; HW +
threshold v3 0.647, v4/v5 0.557; hybrid 0.600 / 0.483 / 0.649; Z-score 0.649; Vanilla 0.164.

Test, at each arm's frozen matched-recall points:

| Method | Recall | Precision | FA [95% CI] | Sudden-drop delay med / p90 | Peak recall |
|---|---|---|---|---|---|
| Vanilla ADWIN (all arms) | 0.567 | 0.305 | 1.149 [1.023, 1.278] | 15 / 35 | 0.533 |
| Z-score (all arms) | 0.656 | 0.678 | 0.277 [0.182, 0.381] | 0 / 0 | 0.548 |
| HW + threshold v3 | 0.672 | 0.726 | 0.314 [0.178, 0.506] | 0 / 0 | **0.624** |
| HW + threshold v4 = v5 | **0.701** | 0.615 | 0.598 [0.287, 1.069] | 0 / 0 | 0.619 |
| SA-ADWIN v3 | 0.593 | 0.581 | 0.381 [0.240, 0.535] | 20 / 25 | 0.515 |
| SA-ADWIN v4 | 0.609 | 0.564 | 0.418 [0.293, 0.553] | 20 / 25 | 0.557 |
| **SA-ADWIN v5** | 0.649 | **0.747** | **0.195** [0.128, 0.272] | 25 / 25 | 0.598 |
| Hybrid v3 / v4 / v5 | 0.592 / 0.631 / 0.577 | 0.546 / 0.686 / 0.622 | 0.631 / 0.387 / 0.476 | 0 / 30, 0 / 0, 0 / 35 | 0.506 / 0.553 / 0.487 |

At the frozen 0.5-budget points: SA-ADWIN v5 0.830 recall at 0.534 FA with sudden-drop delay
15 / 15 (Vanilla's matched-point delay 15 / 35); HW + threshold v5 0.791 at 0.795; Z-score 0.752 at
0.462; Vanilla 0.107 at 0.486. SA-ADWIN v3 0.661 at 0.461.

Paired tests within the v5 arm (Holm for secondary): SA-ADWIN vs Vanilla, recall **+0.082
[0.028, 0.135], p = 0.012**, FA **-0.954 [-1.099, -0.815], p < 0.001** (30/30 sensors); vs HW +
threshold, recall -0.053 (p = 0.003), FA **-0.402 (p = 0.027)**; vs Z-score, recall -0.007
(p = 1.000), FA -0.082 [-0.157, -0.013] (p = 0.697). Within v3: SA-ADWIN vs Vanilla FA -0.769
(p < 0.001); vs HW + threshold and Z-score no FA difference, recall lower (Holm p = 0.016, 0.018).

By sensor type (v5): quiet (19) SA-ADWIN 0.767 recall / 0.157 FA, Z-score 0.760 / 0.152, HW +
threshold 0.830 / 0.786, Vanilla 0.645 / 1.020; congested (11) SA-ADWIN 0.445 / 0.262, Z-score
0.476 / 0.492, HW + threshold 0.480 / 0.273, hybrid 0.342 / 0.166, Vanilla 0.432 / 1.373.

Against the goals (v5, test): **G1 met** (83% fewer false alerts than Vanilla, all 30 sensors);
**G2 met** (recall +8.2 points, significant); **G3 not met** at the declared matched point
(25 vs 15 min, +67%). At the declared 0.5-budget point SA-ADWIN v5's sudden-drop delay equals
Vanilla's matched-point delay (15 min), but G3 was declared at the matched point.

Reading E19:
- **v5 (fixed scaling bounds) is the largest gain in the project.** Against v4, the only change,
  SA-ADWIN's false alerts fell 53% (0.418 -> 0.195) while recall rose (0.609 -> 0.649) and
  rush-hour recall rose (0.557 -> 0.598). Validation predicted it (pAUC 0.551 -> 0.738); the test
  confirmed it (validation -> test FA x1.5, as for other methods).
- **SA-ADWIN v5 is the best method on false alerts and precision in Study 3**: fewer false alerts
  than every other method, significantly fewer than HW + threshold v5; tied with Z-score on recall
  and slightly fewer false alerts (not significant). HW + threshold keeps the highest recall.
- **The delay target is still missed at the declared point.** The bounds cut false alerts, so the
  selection rule picked a lower delta (0.2), which is slower. Along the v5 curve, delay reaches
  15 min from delta 0.5 (recall 0.784, FA 0.316 on test): faster detection costs false alerts,
  but this is not a declared point and is not used for G3.
- **v4 alone was not an improvement:** it doubled HW + threshold's false alerts (0.314 -> 0.598)
  and gave SA-ADWIN more rush-hour recall at slightly more false alerts. MAD spreads are narrower,
  so more readings look unusual. In v5 the bounds, not MAD, made the difference; whether v3 + bounds
  alone would do as well was not tested.
- **Rush hour:** SA-ADWIN v5 beats Vanilla (0.598 vs 0.533) but not HW + threshold (0.624).
- **Congested sensors:** SA-ADWIN v5 has fewer false alerts than Z-score (0.262 vs 0.492) at
  slightly lower recall; quiet sensors: SA-ADWIN v5 and Z-score are level.
- One study, 30 sensors, synthetic incidents; v4 and v5 were designed after seeing Study 2's
  results, so Study 3 is their only unbiased test.

| E20 | 12-06 | Memory and throughput (G4, G5) with the main study's v5 settings | Table below | G4 and G5 met: memory flat from 1x to 4x stream length; SA-ADWIN about 113,000 records per second | done (validation week; test weeks not used) |

**E20 detail.** `python -m sa_adwin.eval.profile --config configs/study3_v5.yaml --settings
configs/tuned_study3_v5.yaml`, run twice as in E9. Station 400027, Study 3 validation week (seed
501) replayed 1x, 2x and 4x (2,016 to 8,064 records), frozen v5 settings at the matched points.

| Method | KB held 1x / 2x / 4x | 4x vs 1x | Records per second, one core (lower of 2 runs) |
|---|---|---|---|
| Z-score | 1.55 / 1.55 / 1.54 | 0.99 | 174,000 |
| HW + threshold | 52 / 50 / 51 | 0.97-0.98 | 162,000 |
| Vanilla ADWIN | 1.52 / 1.49 / 1.46 | 0.96 | 697,000 |
| SA-ADWIN v5 | 52 / 51 / 51 | 0.97-0.98 | 113,000 |
| Hybrid v5 | 51 / 50-51 / 50 | 0.99 | 117,000 |

- **G4 met:** memory does not grow with stream length (4x vs 1x 0.96-0.99); the Holt-Winters
  methods hold about 50 KB, mostly the 2,016 weekly seasonal terms.
- **G5 met:** SA-ADWIN processes about 113,000 records per second on one core, 11x the 10,000
  target; at 5-minute data one core could keep up with about 34 million sensors (113,000 x 300 s).
- The v5 bounds change no cost: same O(1) Holt-Winters update and amortised O(log W) ADWIN.
  Z-score's first run (174,000) was slower than its second (545,000); the lower is reported.

**Template for new rows:** ID, date, commit, command, config change, split and seeds, result,
conclusion, status. Failed and negative runs get a row too.

## 7. Path: what changed our direction

| Date | Expected | Found | What we did |
|---|---|---|---|
| 11-18 | Recent PeMS data, PEMS-BAY as fallback | Account needed | Started on PEMS-BAY |
| 11-18 | One flat drop is enough | One unrealistic shape could favour one method | Five shapes (F7) |
| 11-18 | Balanced factors follow from balanced sensors | Shape totals came out 120 vs 90 | Rotate spare draws across sensors |
| 11-21 | PeMS history downloadable | Site mid-upgrade; feed holds about 35 min (D4) | PEMS-BAY is final (F6) |
| 11-21 | Pick the best-observed 30 sensors | All tie at 100% | Kept lowest IDs; selection rule still open |
| 11-21 | Fit HW with statsmodels | Fitted alpha erases incidents | Small fixed alpha (F8) |
| 11-21 | ADWIN works at its usual delta | Too few points in a short incident | Looser windows, delta to 0.9 (F9) |
| 11-21 | Tuning runs in one sitting | First run stopped by us after about 9 min; nothing had been reported | Save points per method and seed; Z-score arithmetic 10x faster with identical signals (480 runs). Rule F12 unchanged |
| 11-21 | Gap filling is harmless | It uses a later reading | Imputed records skipped (F10) |
| 11-29 | A small alpha keeps incidents in the residual (F8) | Tuning chose alpha 0.1, the grid's largest | Kept the rule's choice; ablation added to open questions |
| 11-29 | Seasonality is SA-ADWIN's main lever | Per-hour spread, robust update and clock 1 matter more; daily pattern adds a modest gain (E11) | Paper framing to follow E11 |

## 8. Threats to validity

- **Construct.** Injected incidents are not real ones. Every `step` starts at full depth in one
  reading, which suits Z-score. Multiplying speed keeps the original noise pattern.
- **Labels.** Real incidents in PEMS-BAY are unlabelled, so some "false" alerts may be true. This
  affects all methods.
- **Delta 0.9.** ADWIN's false-positive guarantee means nothing at such a delta; there it is a plain
  sensitivity knob. Say so in the paper.
- **Latency.** PeMS timestamps mark the start of each 5-min interval, so latency 0 means up to 5 min
  in practice, for all methods. Confirm PEMS-BAY keeps that convention.
- **Sensors.** The lowest 30 IDs may cluster on a few freeways, and 9 of them slow by 15% or less
  at rush hour.
- **Seasonality.** Two calibration weeks give at most 2 readings per weekly slot.
- **Jam shape** takes F from the split being injected. It shapes the labels only; no detector sees it.
- **Independence.** Seeds share traffic, and nearby sensors are correlated, so sensor-level tests
  overstate the evidence.
- **External.** One region, one year (2017), 5-minute data only.
- **Shape mix.** 3 of 5 shapes start abruptly, so pooled recall favours abrupt-change detectors.
  Reported alongside recall weighting abrupt and gradual incidents equally (F13).
- **Development on validation.** v2 changes were made after seeing E7-E8 on the same week. The
  test weeks remain unseen; all variants tried are logged.

## 9. Open questions

1. ~~Tune on validation~~ done (E7). ~~Fix the operating-point rule~~ done (F12).
2. Grid edges (E7): extend alpha and delta as a declared, logged deviation, or keep the grid?
3. Sensor selection: keep the lowest IDs, or choose by a stated rule (e.g. congestion in calibration)?
4. Rerun E3 and E4 as kept scripts, or drop them from the paper.
5. ~~More validation seeds~~ done: 101-105.
8. ~~Ablation of SA-ADWIN's components~~ done (E11). Not tested: interactions between changes.
9. Before the one test run: team sign-off on injection plot, `contracts.py` and `configs/tuned.yaml`.
6. If simple baselines stay ahead, frame the paper on when seasonal removal helps ADWIN and where
   ADWIN stops being useful at 5-minute data.
7. Team sign-off on the injection plot and on `contracts.py` is still open.

## 10. Paper map

**Main study: Study 3 (E19), decided 2026-12-05 (F19).** Studies 1, 2 and the transfer test are
reported in one replication table next to it, never left out.

**Report draft: [REPORT.md](REPORT.md) (2026-12-06, owner's decision).** Two studies in the main
text: Study 1 (E13, E14) and Study 3's v5 arm, called "Study 2" there. The methods section states
that v5 was designed after the Study 2 (E18) test run; Appendix A lists every test run (E13, E16,
E18, E19 v3/v4/v5).

| Section | Source here | State |
|---|---|---|
| Introduction, hypothesis | 1 | ready to draft |
| Related work | 11 | references must be read and checked |
| Data and incident injection | 2, 3; Study 3 data in E19 (D4 2022, Jul 11 - Sep 4, 30 sensors) | ready to draft |
| Methods | 4; v4 and v5 options (F17, F18) | ready to draft; Jasmit review of v4/v5 code pending |
| Experimental setup | 5; E19 declaration and amendment | ready to draft |
| **Main results: Study 3, arms v3 / v4 / v5** (matched-recall table, budget points, tests, by sensor type) | E19 | **test done: paper-ready** |
| Replication table: Study 1 (E13, E14), transfer (E16), Study 2 (E18) | E13, E14, E16, E18 | paper-ready |
| Ablations: robust on/off, m 288/2016, clock 1/32 | E11 (Study 1, validation) | done on validation; multiplicative HW not built |
| Memory and throughput (G4, G5) | E20 (v5 settings, Study 3 validation week); E9 for Study 1 | paper-ready: memory flat 1x-4x, SA-ADWIN 113,000 records/s |
| Discussion, limitations | 7, 8; E19 reading (v4/v5 designed after Study 2; G3 not met) | ready to draft |

## 11. References

Carried over from the project plan. **Not yet verified: read each one before citing.**

- Bifet and Gavalda 2007, *Learning from Time-Changing Data with Adaptive Windowing* (ADWIN)
- Taylor 2003, double seasonal Holt-Winters
- Kim et al., AAAI 2022, critique of point-adjusted scoring
- Li et al. 2018, *Diffusion Convolutional Recurrent Neural Network*, ICLR (PEMS-BAY)
- TRB Circular 326, capacity loss from blocked lanes
- River documentation (ADWIN) and issue #2077 (HoltWinters); pysad PR #504 (ADWIN input range)
- Caltrans PeMS, https://pems.dot.ca.gov (feed and field definitions, viewed 2026-11-21)

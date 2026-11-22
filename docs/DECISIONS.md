# Design decisions

From "Research findings that change the design" in the plan. Add a row for each new decision.

| # | Finding | Why it matters | Decision |
|---|---|---|---|
| F1 | River ADWIN checks for change only every `clock` points (default 32). | At 5-min data that is up to 160 min between checks; the latency target is impossible. | `clock=1` for SA-ADWIN and Vanilla ADWIN. Report the setting. |
| F2 | ADWIN's bound assumes inputs in [0, 1] (pysad PR #504). | Raw speed and residuals differ in scale, so the same delta means different sensitivity. | Map every ADWIN input to [0, 1] with fixed bounds from calibration weeks, then clip. Same rule for both ADWINs. |
| F3 | ADWIN is two-sided: fires on any mean change. | Alerts on incident recovery and speed-ups, doubling false alerts. | Direction filter (newer window slower) + cooldown, applied identically to all 4 methods in post-processing. |
| F4 | Holt-Winters keeps learning during an incident. | Incident is absorbed; residual shrinks and next day's forecast is wrong. | If residual > k sd, update HW with forecast/clipped value. Test as an ablation. |
| F5 | River 0.26.1 HoltWinters additive bug (issue #2077); waits max(2, m) values before starting. | Additive HW from River gives wrong forecasts. | Own HW class (~60 lines, O(1) per update), unit-tested vs statsmodels. |
| F6 | Checked 2026-11-21: PeMS is mid-upgrade. The Clearinghouse page now redirects to a public feed holding only the last ~35 min of 5-min files; no history. | 6 weeks of history cannot be downloaded, and collecting from now would end after the deadline and include Thanksgiving. | **PEMS-BAY is the study dataset** (Feb 27 - Apr 9, 2017). The `pems` loader stays; the new feed has the same first 12 columns. |
| F7 | A flat speed cut is one unrealistic incident shape; queues grow, waves pass, jams settle at a fixed speed. | A method could look good on one shape only. | Five drop shapes (step, ramp, queue, stop_and_go, jam), balanced with severity 20/35/50% and duration 15/30/60 min; 6 per sensor per week, half in rush hour, >= 12 h apart (ADWIN/HW must settle between incidents), never on gap-filled readings. Report recall and delay per shape. |
| F8 | Fitting Holt-Winters to one-step error (statsmodels) gives alpha 0.93-0.99 on 4 of 4 stations tried. | HW copies the last reading, so a sustained drop leaves < 8% of itself in the residual after one step. | alpha is set small in config (0.001) and chosen on validation, not fitted. HW time slots come from the clock (DST gap Mar 12). |
| F9 | ADWIN at delta=0.002 misses a 70% drop lasting 60 min on synthetic data: 12 points are too few for its bound. | Short incidents are near-invisible to both ADWIN methods at usual deltas. | min_window_length=1, grace_period=1, delta swept to 0.9, identical for both ADWINs. Report as a limitation. |
| F10 | Gap filling interpolates to a later reading. | It would leak a future value. | Imputed records are never passed to a detector (all methods). |
| F11 | 'Cooldown' was unspecified. | A method that fires constantly could count as one alert. | 30 min from the alert's start, then it counts again. Same for all methods. |
| F12 | Settings and thresholds can be picked to flatter one method. | The comparison would be biased. | Selection rule R1-R6 in RESEARCH_LOG section 5, committed before tuning. Test runs require the frozen `configs/tuned.yaml`. |

Notes: traffic has daily (288) and weekly (2016) cycles; test both. Avoid METR-LA (~8% missing stored as zeros).

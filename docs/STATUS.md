# Status board

Plan: https://claude.ai/artifact/4ajcgVGSBYti6yWvtjEBRK · Updated: 2026-12-05
State: todo / doing / done. Update your row in the same PR as the change.

| Stage | Owner | Due | Done when | State |
|---|---|---|---|---|
| PeMS account + PEMS-BAY fallback | Om | Nov 18 | Account requested, PEMS-BAY downloaded (docs/DATA.md) | done (PEMS-BAY; PeMS has no history, F6) |
| S0 Acquire | Om | Nov 24 | 6+ weeks, 20-40 mainline stations, one district | done (PEMS-BAY, 30 sensors) |
| S1 Clean + QC | Om | Nov 24 | Gaps <= 3 filled; < 90% observed dropped; QC table saved | done (PEMS-BAY: 325/325 kept, 30 lowest IDs used) |
| S2 Split | Om | Nov 24 | Cal wk 1-2, val wk 3, test wk 4-6 fixed in config | done |
| S3 Inject | Om | Nov 24 | labels.csv; 10 random injections look plausible to all 3 | doing (5 drop shapes, 180 val + 540 per test seed; plot review pending) |
| S4 Replay | Om | Nov 24 | Unit test: no detector can read a future value | done |
| S5 Holt-Winters (own class) | Jasmit | Nov 24 | Matches statsmodels on a fixed series (m=288, 2016) | done (built by Om; Jasmit to review) |
| S5 Vanilla ADWIN + SA-ADWIN | Jasmit | Nov 24 | clock=1, [0,1] scaling, robust HW update | done (built by Om; Jasmit to review) |
| S5 Z-score + HW threshold | Utkarsh | Nov 24 | Pass the shared interface test | done (built by Om; Utkarsh to review) |
| S6 Filter + S7 Evaluate | Utkarsh | Nov 24 | Same path for all 4; hand-checked on 3-incident toy stream | done (built by Om; Utkarsh to review) |
| Shared skeleton (contracts.py, fixtures, config) | Om | Nov 18 | Detector + Signal contract, synthetic fixtures | done (needs Jasmit + Utkarsh approval) |
| **Gate 1** | All | Tue Nov 24 | All 4 methods run on 1 station -> metrics CSV | done (runs; team sign-off pending) |
| S8 Sweeps on validation week | Jasmit + Utkarsh | Dec 1 | Operating points chosen | done, frozen (v3 final round, rule F12, configs/tuned.yaml, RESEARCH_LOG E12) |
| S8 Test runs (all stations x 5 seeds) | Om | Dec 1 | Parallelised; one command reproduces | done (E13 results, E14 intervals and tests) |
| Trade-off curves + matched-recall table | Utkarsh | Dec 1 | Recall vs false alerts per station-day | todo |
| **Gate 2** | All | Tue Dec 1 | Headline table checked vs 5 success criteria | done late (E13: G1, G2, G4, G5 met; G3 not met) |
| Ablations, memory 1x/2x/4x, throughput | Jasmit | Dec 4 | Robust update, 288 vs 2016, clock 1 vs 32 | done on validation (E9 memory/throughput, E11 ablations); test-week versions with the test run |
| Demo plot + README | Om | Dec 4 | One station, alerts from 4 methods | todo |
| **Code freeze** | All | Fri Dec 4 | No method changes after this | todo |
| S9 Report + slides | All | Dec 7 | Every number traces to a results file | doing (docs/REPORT.md drafted: Study 1 + Study 3 v5, all runs in Appendix A; related work and slides todo) |
| Submit | All | Tue Dec 8 | Wed Dec 9 is buffer | todo |
| **Study 2** (Mendeley PeMS D4 2022, F15) | Om | Dec 8 | Same pipeline, declared fixes, one tuning round, one test run | doing (data ready, E15; transfer test done, E16: main result holds; congested/quiet split pending; tuned once, E17, configs/tuned_study2.yaml frozen; test run done, E18: main result replicates, G3 fails; congested/quiet split done) |
| **Study 3** (fresh 2022 weeks; v3, v4 spreads, v5 + scaling bounds; F17, F18) | Om | Dec 8 | All 3 arms tuned once, one test run each, E19 logged; Jasmit reviews holt_winters.py and sa_adwin.py | done (E19: v5 SA-ADWIN fewest false alerts of all methods; G1, G2 met; G3 not met at declared point); Jasmit review pending |

If Gate 1 slips, cut ablations, not the evaluation.

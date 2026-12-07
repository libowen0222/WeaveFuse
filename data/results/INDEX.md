# Result index

Every file is sorted by its canonical key. Numbers follow the order in which the experiments appear in the paper.

| file | experiment | rows | columns |
|---|---|---:|---|
| `01_main_matrix.csv` | E1 main matrix | 2808 | 13 |
| `02_granularity.csv` | E2 granularity ablation | 252 | 11 |
| `03_byzantine_single.csv` | E3 single-round attacks | 2952 | 13 |
| `04_drift_slow.csv` | E4 slow drift | 2376 | 13 |
| `05_drift_tau_sweep.csv` | E5b threshold multiplier sweep | 8910 | 13 |
| `06_calibration_budget.csv` | E5 calibration budget | 108 | 8 |
| `07_longevity.csv` | E6 twelve-round frozen reuse | 108 | 7 |
| `08_dare.csv` | E7a DARE (5 masks per drop rate) | 90 | 6 |
| `09_distillation.csv` | E7b distillation | 27 | 5 |
| `10_inference_cost.csv` | E7c inference cost | 9 | 5 |
| `11_client_diversity.csv` | E7d client diversity | 9 | 3 |
| `12_matrix_seed_agreement.csv` | E7e cross-seed matrix agreement | 9 | 4 |
| `13_hetero_demo.csv` | E9 heterogeneous demo | 6 | 5 |
| `14_matrix_cost.csv` | E10-D1 fusion-matrix storage cost | 108 | 9 |
| `15_calibration_time.csv` | E10-D2 calibration wall clock | 54 | 8 |
| `16_tau_values.csv` | E10-D3 realised thresholds | 36 | 6 |
| `17_clean_gate.csv` | E10-D4 clean-trajectory gate activity | 360 | 10 |
| `18_partial_participation.csv` | E10-D5 partial participation | 108 | 6 |
| `19_fact_sheet.csv` | E8 seed means and spreads | 936 | 11 |

## Source directories
```
outputs/byzantine/
outputs/calibration/
outputs/diagnostics/
outputs/drift/
outputs/extras/
outputs/granularity/
outputs/hetero/
outputs/longevity/
outputs/matrix/
```

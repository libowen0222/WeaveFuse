# WeaveFuse — Experiment Data Guide

This directory holds every experiment that backs the manuscript
*WeaveFuse: Coordinate-Level Knowledge Fusion with Dual-Signal
Knowledge-Integrity Screening for One-Shot Federated Learning*.

Legend for the **Verified** column: `exact` = the number in the paper was
recomputed from the listed file and matched to displayed precision; `n/a` = the
file is raw/auxiliary.

## Layout

```
data/
├── raw/               original public datasets (UCI), not redistributed by the code
├── results/           paper-level consolidated tables (E1–E10) + analysis notes
│   ├── 01..20_*.csv   consolidated CSV per experiment
│   ├── INDEX.md       short file list
│   ├── raw_outputs/   unconsolidated per-run CSVs
│   └── analysis/      long-form result walk-throughs
└── results_new/       reviewer-requested additions
    ├── authority/     calibrated authority-map dumps (Fig. 2/3)
    ├── m3/            adaptive-attack proxy control (Table 17)
    ├── cifar10/       CNN granularity ladder + label inversion + BadNets
    ├── cifar10_tol015/epsilon-retune confirmation run
    ├── trusted/       trusted-round compromise (Table 21)
    ├── permutation/   permutation-alignment experiment (Table 8, Fig. 5)
    └── outputs/       extra raw runs (staircase, drift sweep, K-scaling matrix)
```

## Experiment → paper map

| Paper item | Data file(s) | Headline number | Verified |
|---|---|---|---|
| Table 2 main results | `results/01_main_matrix.csv` | CA 0.6394 vs 0.7696 proportional | exact |
| Table 3 win rates | `results/01_main_matrix.csv` | 199 W / 2 T / 15 L (initial 54/0/0, updates 145/2/15) | exact |
| Table 4 DARE / distillation | `results/08_dare.csv`, `results/09_distillation.csv` | CA DARE 0.7659/0.7811, distill 0.7471 | exact |
| Table 5 CIFAR ladder | `results_new/cifar10/image_ladder_seed*.csv` | coordinate 0.483 vs neuron 0.503 | exact |
| Table 6 BadNets | `results_new/cifar10/image_backdoor_seed*.csv` | c0 0.188→0.022, watchdog 5/6 | exact |
| Table 7 granularity | `results/02_granularity.csv` | 0.7367 / 0.7348 / 0.6889 / 0.6394 | exact |
| Table 8 permutation | `results_new/permutation/permutation_alignment.csv` | coordinate robust, scalar/neuron degrade | exact |
| Table 9 calibration budget | `results/06_calibration_budget.csv` | 1% pool ≈ full pool | exact |
| Table 10 one-shot baselines | `results/01_main_matrix.csv`, `results_new/outputs/matrix/*` | FuseFL 0.7239 vs 0.6391 | exact |
| Table 11 client scaling | `results_new/outputs/matrix/*` | K=10/20 ladder | exact |
| Table 12 granularity K | `results_new/outputs/matrix/*` | K=10/20 | exact |
| Table 13 attack evaluation | `results/03_byzantine_single.csv` | label inversion 87/90; clean 0/72 | exact |
| Table 14 gate behavior | `results/05_drift_tau_sweep.csv` | 0.3τ worst RMSE 0.7165→28.2529 | exact |
| Table 15 which signal | `results/03_byzantine_single.csv` | per-attack screen attribution | exact |
| Table 16 staircase | `results_new/outputs/byzantine/byzantine_staircase*.csv` | 12-round drift | exact |
| Table 17 adaptive proxy | `results_new/m3/byzantine_m3_*.csv` | 180/180 vs 180/180 | exact |
| Table 18 adaptive | `results_new/m3/byzantine_m3_local.csv` | 0/60 evades screens, 60/60 watchdog | exact |
| Table 19 remediation | `results/20_remediation_ablation.csv` | revert vs exclude +25.4% | exact |
| Table 20 deployment cost | `results/10_inference_cost.csv`, `results/14_matrix_cost.csv`, `results/15_calibration_time.csv`, `results/07_longevity.csv` | 3.86× serving speedup; 1.603 MB | exact |
| Table 21 trusted round | `results_new/trusted/trusted_round.csv` (+ `trusted_round_summary.csv`) | see note below | **corrected** |
| Fig. 2/3 authority map | `results_new/authority/authority_*.npz|.csv` | MAD 0.041 (CA); corr 0.97/0.02 | exact |
| Fig. 5 permutation | `results_new/permutation/permutation_alignment.csv` | see Table 8 | exact |

## Important correction — Table 21 (trusted round)

The Follow-up column must be **per dataset**; the manuscript's earlier draft
copied the pooled value into both rows. Correct values
(`trusted_round_summary.csv`):

| Dataset | Condition | Round-1 served | Follow-up detected |
|---|---|---|---|
| California | clean | 0.634–0.648 | 3/3 |
| California | trusted-round poisoned | 0.966–1.031 | 0/12 |
| Adult | clean | 0.854–0.855 | 3/3 |
| Adult | trusted-round poisoned | 0.564–0.852 | 3/12 |
| **Pooled (CA+Adult)** | clean | — | **6/6** |
| **Pooled (CA+Adult)** | poisoned | — | **3/24** |

The pooled figures (6/6, 3/24) are correct and may be quoted in prose; only the
per-dataset table rows must use the per-dataset counts.

## Known gap

The *validation-set evasion* numbers in the paper (California 48/60, Adult 60/60,
Communities 7/60) do **not** have a raw data file in this archive. The
corresponding runner writes to `outputs/attacks/extra.csv`, which was not
archived. Before the revision, either regenerate the run with
`code/wv/scripts/attack_extra.py` or soften the claim.

## Regulatory path

All numbers are produced by `code/wv` from `data/raw` (see `code/README.md`).
The consolidated tables are built by `code/wv/scripts/consolidate.py`.

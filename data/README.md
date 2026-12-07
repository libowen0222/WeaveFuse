# data/

> **Start here:** [`DATA_GUIDE.md`](DATA_GUIDE.md) — maps every result file to the
> paper table/figure, with headline numbers and verification status.

## raw/
Original public datasets used by the tabular benchmarks:
California Housing, Communities and Crime, Adult (UCI). `bike_sharing` is unused by the paper.

## results/
Consolidated, paper-ready tables (E1–E10). `INDEX.md` maps every file to the
experiment it backs. Produced by `code/wv/scripts/consolidate.py`.

## results_new/
The reviewer-requested additions:
- `authority/`     calibrated authority-map dumps (Fig. 5/6)
- `m3/`            adaptive-attack proxy control (local vs server-validation proxy)
- `cifar10/`       CIFAR-10 CNN granularity ladder + label-inversion + BadNets ASR
- `cifar10_tol015/` epsilon-retune confirmation run (seed 2027, tol=0.15)
- `trusted/`       trusted-round compromise (`trusted_round.csv` + corrected `trusted_round_summary.csv`)
- `permutation/`  permutation-alignment experiment (function-preserving hidden-unit permutation; scalar vs neuron-wise vs coordinate)

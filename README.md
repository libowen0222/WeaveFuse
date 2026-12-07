<h2 align="center"><b>The complete experimental dataset is available now under <code>data/</code>.<br>The complete code repository will be made public after the paper is accepted.<br>Readers are welcome to download and cite it.</b></h2>

---

# WeaveFuse — Data and Evaluation Utilities

This repository accompanies the manuscript *WeaveFuse: Coordinate-Level Knowledge
Fusion with Dual-Signal Knowledge-Integrity Screening for One-Shot Federated
Learning*, currently under review. It provides the data-partition utilities, the
evaluation helpers, and the protocol definitions needed to understand how the
benchmark is constructed.

The package is intentionally partial. To respect the review process, the fusion
matrix implementation, the integrity monitors, the training schedule, the
released checkpoints and the full experiment runners are withheld until the
paper is accepted. What is provided here is sufficient to inspect the data
protocol, model template, seed handling and evaluation helpers described in the
paper, but not to reproduce the reported model.

## Contents

```
.
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── LICENSE
├── CITATION.cff
├── src/weavefuse/
│   ├── data/         dataset loading, fixed partition, calibration pool protocol
│   ├── eval/         evaluation table construction and diagnostic utilities
│   ├── models/       dataset loader and model template only
│   └── utils/        deterministic seed handling and path conventions
├── scripts/          selected data/evaluation scripts
├── configs/          withheld configuration summary
└── tests/            smoke, flow and determinism checks for released components
```

## Dataset

The complete experimental dataset is provided under [`data/`](data/). Start with
[`data/DATA_GUIDE.md`](data/DATA_GUIDE.md), which maps every result file to the
paper table or figure and lists the headline number it backs.

```
data/
├── DATA_GUIDE.md      experiment → paper-table/figure map, with headline numbers
├── raw/               original public datasets (California Housing, Communities and Crime, Adult; UCI)
├── results/           paper-level consolidated tables (E1–E10) + raw per-run outputs
└── results_new/       reviewer-requested additions
    ├── authority/     calibrated authority-map dumps
    ├── m3/            adaptive-attack proxy control
    ├── cifar10/       CNN granularity ladder + label inversion + BadNets
    ├── cifar10_tol015/epsilon-retune confirmation run
    ├── trusted/       trusted-round compromise (raw + per-dataset summary)
    └── permutation/   permutation-alignment experiment
```

The raw datasets are redistributed here for convenience with attribution to their
original UCI sources; they remain under their original terms.

### Included

| Area | Description |
|---|---|
| Data protocol | fixed split into pool / validation / update / test, per-dataset client attributes |
| Partition | deterministic client grouping for the three tabular benchmarks |
| Model template | MLP template and dataset loader (no learned fusion matrices) |
| Seed handling | stable per-component seed derivation and reproducibility conventions |
| Evaluation helpers | calibration-budget, longevity, and K-client evaluation scripts |
| Tests | smoke, flow, and determinism checks for the released components |

### Not included yet

- the WeaveFuse fusion-matrix implementation
- the displacement screen, CUSUM and validation watchdog
- the Byzantine / adaptive attack runners
- the CNN benchmark and the trusted-round experiments
- trained weights, learned matrices and generated experiment outputs

These components will be released in full upon acceptance.

## Data preparation

All commands are run from the repository root. The raw datasets are included
under `data/raw/` (see `data/DATA_GUIDE.md` for sources and attribution); they
can also be downloaded from their original public sources.

```bash
export WV_DATA_SEED=0
python -m weavefuse.data.prepare
python -m weavefuse.data.partition
```

Expected outcome: a deterministic pool / validation / update / test partition for
California Housing, Communities and Crime, and Adult, with no record overlapping
multiple splits. The audit must report zero.

## Requirements

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/pip check
```

Validated with Python 3.11, PyTorch 2.15.0, NumPy 2.4.6, pandas 3.1.1 and
scikit-learn 1.9.1.

## Tests

```bash
python -m unittest discover -s tests -v
```

The released tests cover the partition invariants, the model-template smoke
check and seed sensitivity. Tests for the withheld fusion and integrity
components are not part of this package.

## Protocol notes

- Every partition is derived from a fixed data-partition seed; the audit reports
  whether any record appears in more than one split.
- The validation pool is used only for calibration and integrity evaluation; it
  is never used for training.
- Reported standard deviations describe run-to-run variation over independent
  run seeds on unchanged inputs.

## Citation

BibTeX entry and machine-readable metadata:

```bibtex
@article{weavefuse,
  author  = {Li, Bowen and Lu, Yu and Jiang, Nan and Yin, Haibing and Deng, Qingrui and Zhao, Weishen},
  title   = {{WeaveFuse}: Coordinate-Level Knowledge Fusion with Dual-Signal
             Knowledge-Integrity Screening for One-Shot Federated Learning},
  journal = {Knowledge-Based Systems},
  year    = {2026},
  note    = {under review}
}
```

## License

Released under the MIT License; see [LICENSE](LICENSE). Machine-readable citation
metadata is provided in [CITATION.cff](CITATION.cff).

Third-party datasets follow their original terms.

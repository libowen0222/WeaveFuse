<h2 align="center"><b>The complete code repository will be made public after the paper is accepted.<br>Readers are welcome to download and cite it.</b></h2>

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

All commands are run from the repository root. Raw datasets are not
redistributed. Download them from their public sources and place them under
`data/raw/` as described in the manuscript.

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

# Uncertainty Estimation for AV Perception (GTSRB)

CS5801 project: uncertainty estimation and rejection for a traffic-sign classification
perception model, comparing a softmax baseline, MC Dropout, and Deep Ensembles.
Implements the methodology from `proposal.pdf`, substituting GTSRB image
classification for the originally proposed KITTI object detection (see
`report/report.tex`, Introduction, for the rationale).

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
pip install -r requirements.txt
```

Datasets (GTSRB train/test, SVHN test) are downloaded automatically on first run via
`torchvision` into `./data` (~750 MB total). No manual download needed.

If the GTSRB mirror is ever down, switch to the Kaggle "GTSRB - German Traffic Sign"
dataset and adapt `data.py`'s `get_gtsrb_datasets` / `get_gtsrb_test_raw` accordingly.

**Windows note:** if you hit `SSL: CERTIFICATE_VERIFY_FAILED` during download, install
`pip-system-certs` (already in `requirements.txt`) — it patches Python's SSL trust
store to use the Windows certificate store.

## Running

```bash
python experiments.py
```

Trains (or loads, if checkpoints already exist) an ensemble of `M=5` SmallCNN models
for 15 epochs each, evaluates all three uncertainty methods on GTSRB test / SVHN OOD,
runs the corruption (aleatoric) sweep, saves figures to `figures/`, checkpoints to
`checkpoints/`, and metrics to `results.json`. Takes ~45-50 minutes on an 8-core CPU
(no GPU required).

Key CLI flags:

| Flag | Default | Meaning |
|---|---|---|
| `--ensemble` | 5 | Number of independently trained ensemble members `M` |
| `--epochs` | 15 | Training epochs per model |
| `--mc-samples` | 30 | MC Dropout forward passes `T` |
| `--num-workers` | 4 | DataLoader worker processes (image decode/resize is the CPU bottleneck, not model compute) |
| `--corruption-samples` | 1500 | Test-set subsample size for the 15-way (3 corruption types x 5 severities) aleatoric sweep, to keep the default run under ~1 hour |
| `--force-retrain` | off | Ignore existing checkpoints and retrain from scratch |
| `--target-accuracy` | 0.95 | Target accuracy used to tune the validation rejection threshold |

To re-run just the evaluation/figures without retraining, delete nothing (checkpoints
are loaded automatically if present); to force a clean retrain, pass `--force-retrain`.

## Project structure

```
data.py           GTSRB/SVHN loading, 85/15 train/val split, corruption transforms
model.py          SmallCNN (no BatchNorm) + enable_mc_dropout()
uncertainty.py     softmax_baseline / mc_dropout / deep_ensemble
metrics.py        accuracy, ECE + reliability diagram data, accuracy-rejection curve,
                  coverage-at-target-accuracy, OOD AUROC/AUPR
experiments.py    training + evaluation + figure generation + results.json
report/report.tex Compile-ready LaTeX report (consistent with proposal.pdf)
figures/          Generated plots (dataset samples, reliability, rejection curves,
                  OOD histograms, grouped bar, corruption severity)
checkpoints/      Trained model weights (model_0.pt ... model_{M-1}.pt)
results.json      All numeric results (summary metrics, reliability bins, rejection
                  curves, OOD detection, uncertainty histograms, corruption sweep)
```

## Results summary (last full run, seed 42)

| Method | Accuracy | ECE | OOD AUROC | OOD AUPR |
|---|---|---|---|---|
| Softmax baseline | 0.9022 | 0.0506 | 0.8953 | 0.9318 |
| MC Dropout (T=30) | 0.9025 | 0.0120 | 0.9218 | 0.9476 |
| Deep Ensemble (M=5) | 0.9318 | 0.0179 | 0.9481 | 0.9662 |

See `report/report.tex` for full discussion, figures, and the aleatoric/corruption
experiment.

## Report

`report/report.tex` is a compile-ready LaTeX article (standard `article` class,
`graphicx`/`amsmath`/`booktabs`/`hyperref`/`caption`, manual `thebibliography` --
no external `.bib` file needed). Compile with:

```bash
cd report
pdflatex report.tex
pdflatex report.tex   # run twice to resolve figure/table references
```

No local LaTeX distribution was available in the development environment to verify
the compile end-to-end; the file was checked manually for balanced braces/environments
and correctly escaped special characters. If it does not compile cleanly in your
environment, that's the first thing to check.

# NYCU Visual Recognition using Deep Learning 2026 HW1

- **Student ID:** 314551069
- **Name:** KAO YUN CHING

## Introduction

100-class image classification using ResNet101 pretrained on ImageNet.

Key techniques:
- CutMix and MixUp augmentation (25% each, 50% clean per batch)
- Differential learning rates (head: 1e-4, backbone: 1e-5)
- Warmup (5 epochs) + Cosine Annealing LR schedule
- Label smoothing (0.1)

Additional experiment: **Focal Loss** (γ=2.0) vs. CrossEntropy baseline, achieving **+1.67%** improvement (88.00% → 89.67% val acc).

## Environment Setup

```bash
pip install -r requirements.txt
```

**requirements.txt**
```
torch>=2.0.0
torchvision>=0.15.0
tqdm
pandas
matplotlib
scikit-learn
Pillow
```

## Usage

### Training (Baseline)

```bash
python ResNet101_baseline.py
```

Outputs saved to `outputs/`:
- `best_model.pth` — best checkpoint
- `training_log.csv` — per-epoch lr, loss, accuracy
- `training_curve.png` — loss / accuracy / LR curves
- `confusion_matrix.png` — validation confusion matrix
- `val_prediction.csv` — validation predictions
- `prediction.csv` — test set predictions

### Additional Experiment (Focal Loss)

```bash
python additional.py
```

Outputs saved to `output_additional/`:
- `best_model_focal.pth` — best Focal Loss checkpoint
- `training_log_focal.csv` — Focal Loss training log
- `training_curve_focal.png` — Focal Loss training curves
- `confusion_matrix_focal.png` — Focal Loss confusion matrix
- `val_prediction_focal.csv` — Focal Loss val predictions
- `prediction_focal.csv` — Focal Loss test predictions
- `experiment_comparison.png` — CE vs Focal val acc comparison

> CE baseline log is reused from `outputs/training_log.csv` automatically.

## Performance Snapshot

![alt text](image.png)

<!-- Insert leaderboard screenshot here -->

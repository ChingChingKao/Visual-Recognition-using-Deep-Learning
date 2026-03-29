# -*- coding: utf-8 -*-
"""DL HW1 - Additional Experiment: Focal Loss vs CrossEntropy.

Trains ResNet101 twice with identical settings except the loss function:
  - Baseline : CrossEntropyLoss (label smoothing=0.1)
  - Experiment: Focal Loss      (gamma=2.0, label smoothing=0.1)

Hypothesis:
    CrossEntropy treats every sample equally regardless of prediction
    confidence.  Classes that are already well-learned still contribute
    large gradients, potentially overshadowing hard examples.
    Focal Loss down-weights easy samples via (1-p_t)^gamma, forcing the
    model to focus on hard-to-classify instances.  This may improve
    accuracy on rare or visually similar classes.

Outputs (saved to outputs/):
  - training_log_ce.csv        / training_log_focal.csv
  - training_curve_ce.png      / training_curve_focal.png
  - confusion_matrix_ce.png    / confusion_matrix_focal.png
  - val_prediction_ce.csv      / val_prediction_focal.csv
  - prediction_ce.csv          / prediction_focal.csv
  - experiment_comparison.png  (side-by-side val acc curves)
"""

import csv
import math
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms
from tqdm import tqdm

matplotlib.use('Agg')

# ============================================================
# Constants
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = '/home/yunching/dl_vision/HW1/data'
OUT_DIR = os.path.join(BASE_DIR, 'output_additional')

DEVICE_ID = 2
BATCH_SIZE = 64
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
NUM_CLASSES = 100
IMG_SIZE = 320

MIXUP_ALPHA = 0.4
CUTMIX_ALPHA = 1.0
AUG_PROB = 0.5

FOCAL_GAMMA = 2.0        # Focal Loss focusing parameter
LABEL_SMOOTHING = 0.1

os.makedirs(OUT_DIR, exist_ok=True)

torch.backends.cudnn.benchmark = True
device = torch.device(
    f'cuda:{DEVICE_ID}' if torch.cuda.is_available() else 'cpu'
)
print(f'Device: {device}  ({torch.cuda.get_device_name(DEVICE_ID)})')
vram = torch.cuda.get_device_properties(DEVICE_ID).total_memory / 1e9
print(f'VRAM: {vram:.1f} GB')


# ============================================================
# Focal Loss
# ============================================================
class FocalLoss(nn.Module):
    """Focal Loss with optional label smoothing.

    Focal Loss re-weights the standard cross-entropy by
    (1 - p_t)^gamma, suppressing the contribution of well-classified
    samples and focusing training on hard examples.

    Reference:
        Lin et al., "Focal Loss for Dense Object Detection",
        ICCV 2017.

    Args:
        gamma: Focusing parameter. gamma=0 reduces to cross-entropy.
        smoothing: Label smoothing coefficient in [0, 1).
        reduction: 'mean' or 'sum'.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        smoothing: float = 0.1,
        reduction: str = 'mean',
    ):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute focal loss.

        Args:
            inputs: Raw logits of shape (N, C).
            targets: Class indices of shape (N,).

        Returns:
            Scalar loss value.
        """
        num_classes = inputs.size(1)

        # Label smoothing: soft targets
        with torch.no_grad():
            smooth_targets = torch.full_like(
                inputs, self.smoothing / (num_classes - 1)
            )
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        log_prob = F.log_softmax(inputs, dim=1)
        prob = log_prob.exp()

        # p_t: probability assigned to the true class
        p_t = (prob * smooth_targets).sum(dim=1)

        # Focal weight
        focal_weight = (1.0 - p_t) ** self.gamma

        # Soft cross-entropy
        ce = -(smooth_targets * log_prob).sum(dim=1)
        loss = focal_weight * ce

        if self.reduction == 'mean':
            return loss.mean()
        return loss.sum()


# ============================================================
# Data transforms
# ============================================================
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1
    ),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

val_transform = transforms.Compose([
    transforms.Resize(360),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

train_dataset = datasets.ImageFolder(
    root=os.path.join(DATA_DIR, 'train'),
    transform=train_transform
)
val_dataset = datasets.ImageFolder(
    root=os.path.join(DATA_DIR, 'val'),
    transform=val_transform
)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=4, pin_memory=True, persistent_workers=True
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=2, pin_memory=True, persistent_workers=True
)

print(f'Train samples: {len(train_dataset)}')
print(f'Val samples  : {len(val_dataset)}')


# ============================================================
# Model
# ============================================================
def build_model(num_classes: int) -> nn.Module:
    """Build ResNet101 with a custom two-layer MLP head.

    Args:
        num_classes: Number of output classes.

    Returns:
        ResNet101 model with modified FC layer.
    """
    model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, num_classes),
    )
    return model


# ============================================================
# Optimizer & scheduler factory
# ============================================================
def build_optimizer_scheduler(model: nn.Module):
    """Build AdamW optimizer and warmup-cosine scheduler.

    Args:
        model: The model whose parameters to optimise.

    Returns:
        Tuple of (optimizer, scheduler).
    """
    optimizer = optim.AdamW(
        [
            {'params': model.fc.parameters(), 'lr': LEARNING_RATE},
            {
                'params': [
                    p for n, p in model.named_parameters()
                    if 'fc' not in n
                ],
                'lr': LEARNING_RATE * 0.1,
            },
        ],
        weight_decay=1e-4,
    )

    def warmup_cosine(epoch: int) -> float:
        warmup_epochs = 5
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / (NUM_EPOCHS - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=warmup_cosine
    )
    return optimizer, scheduler


# ============================================================
# CutMix / MixUp
# ============================================================
def mixup_data(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = MIXUP_ALPHA,
):
    """Apply MixUp augmentation to a batch.

    Args:
        images: Input tensor of shape (B, C, H, W).
        labels: Label tensor of shape (B,).
        alpha: Beta distribution parameter.

    Returns:
        Tuple of (mixed_images, labels_a, labels_b, lam).
    """
    lam = (
        torch.distributions.Beta(alpha, alpha).sample().item()
        if alpha > 0 else 1.0
    )
    perm = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1 - lam) * images[perm]
    return mixed, labels, labels[perm], lam


def cutmix_data(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = CUTMIX_ALPHA,
):
    """Apply CutMix augmentation to a batch.

    Args:
        images: Input tensor of shape (B, C, H, W).
        labels: Label tensor of shape (B,).
        alpha: Beta distribution parameter.

    Returns:
        Tuple of (mixed_images, labels_a, labels_b, lam).
    """
    lam = (
        torch.distributions.Beta(alpha, alpha).sample().item()
        if alpha > 0 else 1.0
    )
    _, _, h, w = images.size()
    perm = torch.randperm(images.size(0), device=images.device)

    cut_ratio = math.sqrt(1.0 - lam)
    cut_h, cut_w = int(h * cut_ratio), int(w * cut_ratio)
    cx = torch.randint(w, (1,)).item()
    cy = torch.randint(h, (1,)).item()
    x1 = max(cx - cut_w // 2, 0)
    x2 = min(cx + cut_w // 2, w)
    y1 = max(cy - cut_h // 2, 0)
    y2 = min(cy + cut_h // 2, h)

    mixed = images.clone()
    mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
    lam = 1.0 - (x2 - x1) * (y2 - y1) / (h * w)
    return mixed, labels, labels[perm], lam


def mixed_criterion(
    loss_fn: nn.Module,
    outputs: torch.Tensor,
    labels_a: torch.Tensor,
    labels_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """Weighted combination of two loss terms.

    Args:
        loss_fn: Loss function module.
        outputs: Model logits.
        labels_a: Primary labels.
        labels_b: Secondary labels.
        lam: Mixing coefficient.

    Returns:
        Scalar weighted loss.
    """
    return (
        lam * loss_fn(outputs, labels_a)
        + (1 - lam) * loss_fn(outputs, labels_b)
    )


# ============================================================
# Training / evaluation
# ============================================================
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
) -> tuple[float, float]:
    """Run one training epoch with CutMix/MixUp augmentation.

    Args:
        model: Model to train.
        loader: Training DataLoader.
        optimizer: Optimizer.
        loss_fn: Loss function.

    Returns:
        Tuple of (avg_loss, accuracy).
    """
    model.train()
    total_loss, correct, total = 0.0, 0.0, 0

    for images, labels in tqdm(loader, desc='Training', leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        r = torch.rand(1).item()
        if r < AUG_PROB * 0.5:
            images, labels_a, labels_b, lam = cutmix_data(images, labels)
            outputs = model(images)
            loss = mixed_criterion(loss_fn, outputs, labels_a, labels_b, lam)
        elif r < AUG_PROB:
            images, labels_a, labels_b, lam = mixup_data(images, labels)
            outputs = model(images)
            loss = mixed_criterion(loss_fn, outputs, labels_a, labels_b, lam)
        else:
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            labels_a, lam = labels, 1.0

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        _, predicted = outputs.max(1)
        correct += lam * predicted.eq(labels_a).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    return_preds: bool = False,
) -> tuple:
    """Evaluate model on a dataset.

    Args:
        model: Model to evaluate.
        loader: Evaluation DataLoader.
        loss_fn: Loss function.
        return_preds: If True, return predictions and ground truths.

    Returns:
        (avg_loss, accuracy) or (avg_loss, accuracy, preds, labels).
    """
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Evaluating', leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
            if return_preds:
                all_preds.extend(predicted.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    if return_preds:
        return avg_loss, accuracy, all_preds, all_labels
    return avg_loss, accuracy


# ============================================================
# Logging & plotting helpers
# ============================================================
def init_log(path: str) -> None:
    """Initialise training log CSV with headers.

    Args:
        path: Output CSV path.
    """
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'epoch', 'lr',
            'train_loss', 'train_acc',
            'val_loss', 'val_acc',
        ])


def append_log(path: str, row: list) -> None:
    """Append a row to the training log CSV.

    Args:
        path: Output CSV path.
        row: List of values to append.
    """
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row)


def plot_training_curves(log_path: str, out_path: str, title: str) -> None:
    """Plot loss, accuracy, and LR curves from a training log.

    Args:
        log_path: Path to training log CSV.
        out_path: Output PNG path.
        title: Plot title.
    """
    df = pd.read_csv(log_path)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(title, fontsize=14)

    axes[0].plot(df['epoch'], df['train_loss'], label='Train Loss')
    axes[0].plot(df['epoch'], df['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(df['epoch'], df['train_acc'] * 100, label='Train Acc')
    axes[1].plot(df['epoch'], df['val_acc'] * 100, label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(df['epoch'], df['lr'], color='green')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('Learning Rate Schedule')
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f'Saved training curves -> {out_path}')


def plot_confusion_matrix(
    labels: list,
    preds: list,
    class_names: list,
    out_path: str,
    title: str,
) -> None:
    """Compute and save a confusion matrix plot.

    Args:
        labels: Ground-truth indices.
        preds: Predicted indices.
        class_names: List of class name strings.
        out_path: Output PNG path.
        title: Plot title.
    """
    cm = confusion_matrix(labels, preds)
    fig_size = max(20, len(class_names) // 3)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )
    disp.plot(ax=ax, xticks_rotation=90, colorbar=False, cmap='Blues')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f'Saved confusion matrix -> {out_path}')


def plot_comparison(log_ce: str, log_focal: str, out_path: str) -> None:
    """Plot val accuracy comparison between CE and Focal Loss.

    Args:
        log_ce: Path to CrossEntropy training log CSV.
        log_focal: Path to Focal Loss training log CSV.
        out_path: Output PNG path.
    """
    df_ce = pd.read_csv(log_ce)
    df_focal = pd.read_csv(log_focal)

    plt.figure(figsize=(8, 5))
    plt.plot(
        df_ce['epoch'], df_ce['val_acc'] * 100,
        label='CrossEntropy (baseline)', linewidth=2
    )
    plt.plot(
        df_focal['epoch'], df_focal['val_acc'] * 100,
        label=f'Focal Loss (γ={FOCAL_GAMMA})', linewidth=2
    )
    plt.xlabel('Epoch')
    plt.ylabel('Val Accuracy (%)')
    plt.title('Validation Accuracy: CrossEntropy vs Focal Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f'Saved comparison plot -> {out_path}')


# ============================================================
# Test dataset
# ============================================================
def get_idx_to_class(data_dir: str) -> dict:
    """Build mapping from model output index to original class label.

    Args:
        data_dir: Root data directory containing 'train' subfolder.

    Returns:
        Dict mapping int index -> int class label.
    """
    ds = datasets.ImageFolder(root=os.path.join(data_dir, 'train'))
    return {v: int(k) for k, v in ds.class_to_idx.items()}


class TestDataset(Dataset):
    """Dataset for unlabelled test images."""

    def __init__(self, test_dir: str, transform=None):
        """Initialise TestDataset.

        Args:
            test_dir: Directory containing test images.
            transform: Optional torchvision transform.
        """
        self.test_dir = test_dir
        self.transform = transform
        self.images = sorted(os.listdir(test_dir))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img_name = self.images[idx]
        image = Image.open(
            os.path.join(self.test_dir, img_name)
        ).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, os.path.splitext(img_name)[0]


# ============================================================
# Generic run: train + evaluate + save outputs
# ============================================================
def run_experiment(
    tag: str,
    loss_fn: nn.Module,
) -> float:
    """Train and evaluate one experiment run.

    Args:
        tag: Short identifier, e.g. 'ce' or 'focal'.
        loss_fn: Loss function to use during training.

    Returns:
        Best validation accuracy achieved.
    """
    save_path = os.path.join(BASE_DIR, f'best_model_{tag}.pth')
    log_path = os.path.join(OUT_DIR, f'training_log_{tag}.csv')
    curve_path = os.path.join(OUT_DIR, f'training_curve_{tag}.png')
    cm_path = os.path.join(OUT_DIR, f'confusion_matrix_{tag}.png')
    val_pred_path = os.path.join(OUT_DIR, f'val_prediction_{tag}.csv')
    csv_path = os.path.join(OUT_DIR, f'prediction_{tag}.csv')

    print(f'\n{"="*60}')
    print(f'  Experiment: {tag.upper()}  |  Loss: {loss_fn.__class__.__name__}')
    print(f'{"="*60}')

    model = build_model(NUM_CLASSES).to(device)
    optimizer, scheduler = build_optimizer_scheduler(model)
    print(
        f'Parameters: '
        f'{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M'
    )

    init_log(log_path)
    best_val_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch [{epoch + 1}/{NUM_EPOCHS}]')
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, loss_fn
        )
        val_loss, val_acc = evaluate(model, val_loader, loss_fn)
        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        print(f'  LR        : {current_lr:.6f}')
        print(
            f'  Train Loss: {train_loss:.4f} '
            f'| Train Acc: {train_acc * 100:.2f}%'
        )
        print(
            f'  Val   Loss: {val_loss:.4f} '
            f'| Val   Acc: {val_acc * 100:.2f}%'
        )

        append_log(log_path, [
            epoch + 1,
            round(current_lr, 8),
            round(train_loss, 6),
            round(train_acc, 6),
            round(val_loss, 6),
            round(val_acc, 6),
        ])

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(
                f'  ✅ Saved best model '
                f'(Val Acc: {val_acc * 100:.2f}%)'
            )

    print(f'\n[{tag.upper()}] Best val acc: {best_val_acc * 100:.2f}%')

    # Training curves
    plot_training_curves(
        log_path, curve_path,
        f'Training Curves — {loss_fn.__class__.__name__}'
    )

    # Val predictions + confusion matrix
    model.load_state_dict(
        torch.load(save_path, map_location=device)
    )
    _, _, val_preds, val_labels = evaluate(
        model, val_loader, loss_fn, return_preds=True
    )

    idx_to_classname = {v: k for k, v in val_dataset.class_to_idx.items()}
    class_names = [idx_to_classname[i] for i in range(NUM_CLASSES)]

    val_pred_df = pd.DataFrame({
        'true_label': [idx_to_classname[lbl] for lbl in val_labels],
        'pred_label': [idx_to_classname[p] for p in val_preds],
        'correct': [lbl == p for lbl, p in zip(val_labels, val_preds)],
    })
    val_pred_df.to_csv(val_pred_path, index=False)
    print(f'Saved val predictions -> {val_pred_path}')

    plot_confusion_matrix(
        val_labels, val_preds, class_names, cm_path,
        f'Confusion Matrix — {loss_fn.__class__.__name__}'
    )

    # Test predictions
    print(f'\nGenerating test predictions for [{tag}]...')
    idx_to_class = get_idx_to_class(DATA_DIR)
    test_dataset = TestDataset(
        test_dir=os.path.join(DATA_DIR, 'test'),
        transform=val_transform,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=2
    )

    all_preds, all_names = [], []
    with torch.no_grad():
        for images, img_names in tqdm(test_loader, desc='Predicting'):
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(
                [idx_to_class[p.item()] for p in predicted]
            )
            all_names.extend(img_names)

    pred_df = pd.DataFrame(
        {'image_name': all_names, 'pred_label': all_preds}
    )
    pred_df.to_csv(csv_path, index=False)
    print(f'Saved test predictions -> {csv_path}')

    return best_val_acc


# ============================================================
# Main: run experiments
# ============================================================
# CE baseline log path — reuse existing results if available,
# otherwise run CE from scratch.
CE_LOG_EXISTING = os.path.join(BASE_DIR, 'outputs', 'training_log.csv')  # 原本的 CE 結果
ce_log_path = os.path.join(OUT_DIR, 'training_log_ce.csv')

focal_loss = FocalLoss(gamma=FOCAL_GAMMA, smoothing=LABEL_SMOOTHING)

if os.path.exists(CE_LOG_EXISTING):
    # Reuse existing CE results — copy log for comparison plot
    import shutil
    shutil.copy(CE_LOG_EXISTING, ce_log_path)
    df_existing = pd.read_csv(CE_LOG_EXISTING)
    best_ce = df_existing['val_acc'].max()
    print(f'\n[CE] Reusing existing results. Best val acc: {best_ce * 100:.2f}%')
else:
    # No existing results — run CE from scratch
    ce_loss = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    best_ce = run_experiment('ce', ce_loss)

# Always run Focal Loss experiment
best_focal = run_experiment('focal', focal_loss)

# Comparison plot
comparison_path = os.path.join(OUT_DIR, 'experiment_comparison.png')
plot_comparison(
    ce_log_path,
    os.path.join(OUT_DIR, 'training_log_focal.csv'),
    comparison_path,
)

print('\n' + '=' * 60)
print('  EXPERIMENT SUMMARY')
print('=' * 60)
print(f'  CrossEntropy  best val acc : {best_ce * 100:.2f}%')
print(f'  Focal Loss    best val acc : {best_focal * 100:.2f}%')
delta = (best_focal - best_ce) * 100
sign = '+' if delta >= 0 else ''
print(f'  Delta                      : {sign}{delta:.2f}%')
print('=' * 60)
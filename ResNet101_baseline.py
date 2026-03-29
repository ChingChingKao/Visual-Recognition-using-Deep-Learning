# -*- coding: utf-8 -*-

from tqdm import tqdm
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from PIL import Image
import torch.optim as optim
import torch.nn as nn
import torch
import pandas as pd
import matplotlib.pyplot as plt
import math
import os
import csv

import matplotlib
matplotlib.use('Agg')

# Constants
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = '/home/yunching/dl_vision/HW1/data'
OUT_DIR = os.path.join(BASE_DIR, 'outputs')

SAVE_PATH = os.path.join(BASE_DIR, 'best_model.pth')
CSV_PATH = os.path.join(OUT_DIR, 'prediction.csv')
VAL_PRED_PATH = os.path.join(OUT_DIR, 'val_prediction.csv')
LOG_PATH = os.path.join(OUT_DIR, 'training_log.csv')
CURVE_PATH = os.path.join(OUT_DIR, 'training_curve.png')
CM_PATH = os.path.join(OUT_DIR, 'confusion_matrix.png')

DEVICE_ID = 2
BATCH_SIZE = 64
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
NUM_CLASSES = 100
IMG_SIZE = 320

MIXUP_ALPHA = 0.4
CUTMIX_ALPHA = 1.0
AUG_PROB = 0.5

os.makedirs(OUT_DIR, exist_ok=True)

torch.backends.cudnn.benchmark = True
device = torch.device(
    f'cuda:{DEVICE_ID}' if torch.cuda.is_available() else 'cpu'
)
print(f'Device: {device}  ({torch.cuda.get_device_name(DEVICE_ID)})')
vram = torch.cuda.get_device_properties(DEVICE_ID).total_memory / 1e9
print(f'VRAM: {vram:.1f} GB')


# Data transforms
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


# Model
def build_model(num_classes: int) -> nn.Module:
    model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, num_classes),
    )
    return model


model = build_model(NUM_CLASSES).to(device)
print(f'Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M')


# Loss, optimizer, scheduler
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

optimizer = optim.AdamW(
    [
        {'params': model.fc.parameters(), 'lr': LEARNING_RATE},
        {
            'params': [
                p for n, p in model.named_parameters() if 'fc' not in n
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


scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_cosine)


# CutMix / MixUp
def mixup_data(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = MIXUP_ALPHA,
):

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

    return lam * loss_fn(outputs, labels_a) + (1 - lam) * \
        loss_fn(outputs, labels_b)


# ============================================================
# Training / evaluation
# ============================================================
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
) -> tuple[float, float]:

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


# Logging helpers
def init_log(path: str) -> None:
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'epoch', 'lr',
            'train_loss', 'train_acc',
            'val_loss', 'val_acc',
        ])


def append_log(path: str, row: list) -> None:
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row)


# Plotting helpers
def plot_training_curves(log_path: str, out_path: str) -> None:

    df = pd.read_csv(log_path)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Training Curves', fontsize=14)

    # Loss
    axes[0].plot(df['epoch'], df['train_loss'], label='Train Loss')
    axes[0].plot(df['epoch'], df['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy
    axes[1].plot(df['epoch'], df['train_acc'] * 100, label='Train Acc')
    axes[1].plot(df['epoch'], df['val_acc'] * 100, label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    # Learning rate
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
) -> None:

    cm = confusion_matrix(labels, preds)
    fig_size = max(20, len(class_names) // 3)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )
    disp.plot(ax=ax, xticks_rotation=90, colorbar=False, cmap='Blues')
    ax.set_title('Confusion Matrix (Validation)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f'Saved confusion matrix -> {out_path}')


# Main training loop
init_log(LOG_PATH)
best_val_acc = 0.0

for epoch in range(NUM_EPOCHS):
    print(f'\nEpoch [{epoch + 1}/{NUM_EPOCHS}]')

    train_loss, train_acc = train_one_epoch(
        model, train_loader, optimizer, criterion
    )
    val_loss, val_acc = evaluate(model, val_loader, criterion)
    scheduler.step()

    current_lr = optimizer.param_groups[0]['lr']
    print(f'  LR        : {current_lr:.6f}')
    print(
        f'  Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}%')
    print(f'  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc * 100:.2f}%')

    append_log(LOG_PATH, [
        epoch + 1,
        round(current_lr, 8),
        round(train_loss, 6),
        round(train_acc, 6),
        round(val_loss, 6),
        round(val_acc, 6),
    ])

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), SAVE_PATH)
        print(f'  ✅ Saved best model (Val Acc: {val_acc * 100:.2f}%)')

print(f'\nTraining complete. Best val acc: {best_val_acc * 100:.2f}%')

# Plot training curves after training
plot_training_curves(LOG_PATH, CURVE_PATH)


# Validation predictions + confusion matrix
print('\nGenerating val predictions and confusion matrix...')
model.load_state_dict(torch.load(SAVE_PATH, map_location=device))

_, _, val_preds, val_labels = evaluate(
    model, val_loader, criterion, return_preds=True
)

# Map index -> class name
idx_to_classname = {v: k for k, v in val_dataset.class_to_idx.items()}
class_names = [idx_to_classname[i] for i in range(NUM_CLASSES)]

# Save val predictions CSV
val_pred_df = pd.DataFrame({
    'true_label': [idx_to_classname[lbl] for lbl in val_labels],
    'pred_label': [idx_to_classname[p] for p in val_preds],
    'correct': [lbl == p for lbl, p in zip(val_labels, val_preds)],
})
val_pred_df.to_csv(VAL_PRED_PATH, index=False)
print(f'Saved val predictions -> {VAL_PRED_PATH}')

# Confusion matrix
plot_confusion_matrix(val_labels, val_preds, class_names, CM_PATH)


# Test set prediction -> prediction.csv
def get_idx_to_class(data_dir: str) -> dict:
    ds = datasets.ImageFolder(root=os.path.join(data_dir, 'train'))
    return {v: int(k) for k, v in ds.class_to_idx.items()}


class TestDataset(Dataset):

    def __init__(self, test_dir: str, transform=None):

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


print('\nGenerating test predictions...')
idx_to_class = get_idx_to_class(DATA_DIR)

test_dataset = TestDataset(
    test_dir=os.path.join(DATA_DIR, 'test'),
    transform=val_transform,
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2
)

all_preds, all_names = [], []
with torch.no_grad():
    for images, img_names in tqdm(test_loader, desc='Predicting'):
        images = images.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        all_preds.extend([idx_to_class[p.item()] for p in predicted])
        all_names.extend(img_names)

pred_df = pd.DataFrame({'image_name': all_names, 'pred_label': all_preds})
pred_df.to_csv(CSV_PATH, index=False)
print(f'Saved test predictions -> {CSV_PATH}')
print(pred_df.head(10))

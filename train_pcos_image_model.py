"""
PCOS Image Classification Model Training
=========================================
Dataset: PCOS Diagnosis (COCO format) - train/valid/test splits
Model:   EfficientNet-B0 (pretrained, fine-tuned for binary classification)
Output:  models/PCOS_image_model.pth
"""

import os
import json
import time
import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
DATA_DIR  = BASE_DIR / "image_analysis" / "PCOS Diagnosis.v6i.coco"
MODEL_OUT = BASE_DIR / "models" / "PCOS_image_model.pth"

SPLITS = {
    "train": DATA_DIR / "train",
    "valid": DATA_DIR / "valid",
    "test":  DATA_DIR / "test",
}

# ── Config ─────────────────────────────────────────────────────────────────────
NUM_EPOCHS  = 25
BATCH_SIZE  = 8         # Reduced from 16 to avoid MemoryErrors on CPU
LR          = 1e-4
IMG_SIZE    = 224
NUM_WORKERS = 0       # keep 0 for Windows compatibility
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── COCO Dataset ───────────────────────────────────────────────────────────────
class PCOSCocoDataset(Dataset):
    """
    Reads COCO annotations to build a binary classification dataset.
    Each image is assigned the class of the most frequent annotation category.
    Images with no annotations default to 'normal'.
    """

    def __init__(self, split_dir: Path, transform=None):
        self.split_dir = split_dir
        self.transform = transform
        self.samples   = []        # list of (img_path, label)
        self.classes   = []        # ["normal", "pcos"]  (sorted)

        ann_file = split_dir / "_annotations.coco.json"
        if not ann_file.exists():
            raise FileNotFoundError(f"Annotation file not found: {ann_file}")

        with open(ann_file, "r") as f:
            coco = json.load(f)

        # Build category map: id -> name (lower-cased)
        cat_map = {c["id"]: c["name"].lower() for c in coco["categories"]}

        # Detect class set from category names
        # Treat anything containing "pcos" or "pco" as positive
        def _is_pcos(name):
            return "pcos" in name or name.startswith("pco")

        # Count annotations per image
        img_ann_count = {}      # image_id -> {cat_name: count}
        for ann in coco["annotations"]:
            iid  = ann["image_id"]
            name = cat_map.get(ann["category_id"], "unknown")
            img_ann_count.setdefault(iid, {})
            img_ann_count[iid][name] = img_ann_count[iid].get(name, 0) + 1

        # Assign label per image
        all_labels = set()
        for img_info in coco["images"]:
            iid      = img_info["id"]
            img_path = split_dir / img_info["file_name"]
            if not img_path.exists():
                continue

            # Majority category name for this image
            ann_counts = img_ann_count.get(iid, {})
            if ann_counts:
                dominant = max(ann_counts, key=ann_counts.get)
            else:
                dominant = "normal"

            label = "pcos" if _is_pcos(dominant) else "normal"
            all_labels.add(label)
            self.samples.append((img_path, label))

        self.classes   = sorted(all_labels)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        # Convert string labels to indices
        self.samples = [(p, self.class_to_idx[l]) for p, l in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ── Transforms ─────────────────────────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# ── Data Loaders ───────────────────────────────────────────────────────────────
def build_loaders():
    train_ds = PCOSCocoDataset(SPLITS["train"], transform=train_tf)
    valid_ds = PCOSCocoDataset(SPLITS["valid"], transform=val_tf)
    test_ds  = PCOSCocoDataset(SPLITS["test"],  transform=val_tf)

    print(f"\nClasses : {train_ds.classes}")
    print(f"Train   : {len(train_ds)} images")
    print(f"Valid   : {len(valid_ds)} images")
    print(f"Test    : {len(test_ds)}  images\n")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)
    valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    return train_loader, valid_loader, test_loader, len(train_ds.classes)


# ── Model ──────────────────────────────────────────────────────────────────────
def build_model(num_classes: int):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model.to(DEVICE)


# ── Training Loop ──────────────────────────────────────────────────────────────
def train_model(model, train_loader, valid_loader, num_epochs):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_acc   = 0.0
    best_wts   = copy.deepcopy(model.state_dict())

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        # ── Train phase
        model.train()
        running_loss = 0.0
        running_correct = 0
        total = 0

        for i, (imgs, labels) in enumerate(train_loader):
            if epoch == 1 and i == 0:
                print(f"--- Debug: Batch {i} labels: {labels}")
                print(f"--- Debug: Batch {i} image shape: {imgs.shape}")

            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            if epoch == 1 and i == 0:
                print(f"--- Debug: Basic forward pass starting...")

            outputs = model(imgs)

            if epoch == 1 and i == 0:
                print(f"--- Debug: Basic forward pass done.")

            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, preds = torch.max(outputs, 1)
            running_loss    += loss.item() * imgs.size(0)
            running_correct += (preds == labels).sum().item()
            total           += imgs.size(0)

        train_loss = running_loss / total
        train_acc  = running_correct / total

        # ── Val phase
        model.eval()
        val_correct = 0
        val_total   = 0
        with torch.no_grad():
            for imgs, labels in valid_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total   += imgs.size(0)

        val_acc = val_correct / val_total if val_total else 0
        scheduler.step()

        elapsed = time.time() - t0
        print(f"Epoch [{epoch:02d}/{num_epochs}]  "
              f"Loss: {train_loss:.4f}  "
              f"Train Acc: {train_acc*100:.1f}%  "
              f"Val Acc: {val_acc*100:.1f}%  "
              f"({elapsed:.1f}s)")

        if val_acc > best_acc:
            best_acc = val_acc
            best_wts = copy.deepcopy(model.state_dict())
            print(f"  [OK] New best validation accuracy: {best_acc*100:.1f}%")

    model.load_state_dict(best_wts)
    return model, best_acc


# ── Evaluation ─────────────────────────────────────────────────────────────────
def evaluate(model, loader, split_name="Test"):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total   += imgs.size(0)
    acc = correct / total if total else 0
    print(f"\n{split_name} Accuracy: {acc*100:.2f}%  ({correct}/{total} correct)")
    return acc


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  PCOS Image Classification — EfficientNet-B0")
    print("=" * 60)
    print(f"Device : {DEVICE}")

    # Check required packages
    try:
        import torchvision
    except ImportError:
        print("\n[ERROR] torchvision not installed.")
        print("  Run: pip install torch torchvision")
        return

    train_loader, valid_loader, test_loader, num_classes = build_loaders()
    model = build_model(num_classes)

    print(f"\nModel   : EfficientNet-B0 (pretrained ImageNet)")
    print(f"Classes : {num_classes}")
    print(f"Epochs  : {NUM_EPOCHS}")
    print(f"Batch   : {BATCH_SIZE}")
    print(f"LR      : {LR}\n")
    print("-" * 60)

    model, best_val_acc = train_model(model, train_loader, valid_loader, NUM_EPOCHS)

    # Test evaluation
    test_acc = evaluate(model, test_loader, split_name="Test")

    # Save model
    MODEL_OUT.parent.mkdir(exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "num_classes":      num_classes,
        "val_acc":          best_val_acc,
        "test_acc":         test_acc,
        "img_size":         IMG_SIZE,
    }, MODEL_OUT)

    print(f"\n[DONE] Model saved to: {MODEL_OUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()

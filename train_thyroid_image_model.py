"""
Thyroid Nodule Detection Model Training
=========================================
Dataset: Thyroid Nodule (YOLOv11 format) - train/valid/test splits
Model:   YOLOv11n (Ultralytics) — object detection
Output:  models/Thyroid_yolo_model.pt
"""

import os
import sys
import shutil
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
DATA_DIR  = BASE_DIR / "image_analysis" / "Thyroid Nodule.v2i.yolov11"
MODEL_OUT = BASE_DIR / "models" / "Thyroid_yolo_model.pt"
DATA_YAML = DATA_DIR / "data.yaml"

# ── Config ─────────────────────────────────────────────────────────────────────
EPOCHS     = 50
IMG_SIZE   = 640
BATCH_SIZE = 16
BASE_MODEL = "yolo11n.pt"      # nano – fast to train; change to yolo11s.pt for better accuracy
PROJECT    = str(BASE_DIR / "runs" / "thyroid")
RUN_NAME   = "thyroid_nodule_v1"


def patch_data_yaml():
    """
    Fix the data.yaml paths to be absolute so YOLO can find the images
    regardless of the current working directory.
    """
    import yaml

    with open(DATA_YAML, "r") as f:
        cfg = yaml.safe_load(f)

    train_path = DATA_DIR / "train" / "images"
    val_path   = DATA_DIR / "valid" / "images"
    test_path  = DATA_DIR / "test"  / "images"

    cfg["train"] = str(train_path)
    cfg["val"]   = str(val_path)
    cfg["test"]  = str(test_path)

    # Write patched yaml to a temp file to avoid modifying the original
    patched_yaml = BASE_DIR / "thyroid_data_patched.yaml"
    with open(patched_yaml, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    return patched_yaml


def main():
    print("=" * 60)
    print("  Thyroid Nodule Detection — YOLOv11n")
    print("=" * 60)

    # ── Check ultralytics ─────────────────────────────────────────────────────
    try:
        from ultralytics import YOLO
    except ImportError:
        print("\n[ERROR] ultralytics not installed.")
        print("  Run:  pip install ultralytics")
        sys.exit(1)

    # ── Check PyYAML ─────────────────────────────────────────────────────────
    try:
        import yaml
    except ImportError:
        print("\n[ERROR] PyYAML not installed.")
        print("  Run:  pip install pyyaml")
        sys.exit(1)

    # ── Validate dataset ──────────────────────────────────────────────────────
    if not DATA_YAML.exists():
        print(f"\n[ERROR] data.yaml not found at:\n  {DATA_YAML}")
        sys.exit(1)

    for split in ("train", "valid", "test"):
        img_dir = DATA_DIR / split / "images"
        if not img_dir.exists():
            print(f"[WARNING] Missing images directory: {img_dir}")

    # ── Patch yaml with absolute paths ────────────────────────────────────────
    patched_yaml = patch_data_yaml()
    print(f"\nDataset YAML : {patched_yaml}")
    print(f"Epochs       : {EPOCHS}")
    print(f"Image size   : {IMG_SIZE}")
    print(f"Batch size   : {BATCH_SIZE}")
    print(f"Base model   : {BASE_MODEL}")
    print("-" * 60)

    # ── Load model ─────────────────────────────────────────────────────────────
    last_checkpoint = Path(PROJECT) / RUN_NAME / "weights" / "last.pt"

    if last_checkpoint.exists():
        print(f"\n[INFO] Found existing checkpoint: {last_checkpoint}")
        print("Resuming training from the last saved state...")
        model = YOLO(last_checkpoint)
        resume_flag = True
    else:
        print(f"\nLoading pretrained model: {BASE_MODEL}")
        model = YOLO(BASE_MODEL)
        resume_flag = False

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\nStarting training...\n")
    results = model.train(
        data      = str(patched_yaml),
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH_SIZE,
        project   = PROJECT,
        name      = RUN_NAME,
        exist_ok  = True,
        resume    = resume_flag,  # Continue where it left off
        patience  = 15,          # early stopping patience
        save      = True,
        plots     = True,
    )

    # ── Evaluate on test set ──────────────────────────────────────────────────
    print("\nEvaluating on test set...")
    metrics = model.val(
        data  = str(patched_yaml),
        split = "test",
    )
    print(f"\nTest mAP@0.5    : {metrics.box.map50:.4f}")
    print(f"Test mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision        : {metrics.box.mp:.4f}")
    print(f"Recall           : {metrics.box.mr:.4f}")

    # ── Copy best model to models/ ─────────────────────────────────────────────
    MODEL_OUT.parent.mkdir(exist_ok=True)
    best_pt = Path(PROJECT) / RUN_NAME / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy(best_pt, MODEL_OUT)
        print(f"\n✅ Best model saved to: {MODEL_OUT}")
    else:
        last_pt = Path(PROJECT) / RUN_NAME / "weights" / "last.pt"
        if last_pt.exists():
            shutil.copy(last_pt, MODEL_OUT)
            print(f"\n✅ Last model saved to: {MODEL_OUT}")
        else:
            print(f"\n[WARNING] Could not find trained weights to copy.")

    # Clean up patched yaml
    if patched_yaml.exists():
        patched_yaml.unlink()

    print("=" * 60)


if __name__ == "__main__":
    main()

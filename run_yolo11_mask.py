"""
YOLOv11 Face Mask Detection — Complete Pipeline
================================================
Dataset prep (VOC XML → YOLO TXT) + Train + Evaluate + Predict

Dataset: https://www.kaggle.com/datasets/andrewmvd/face-mask-detection
Classes: with_mask (0), without_mask (1), mask_weared_incorrect (2)
"""

import os
import sys
import glob
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

CLASS_MAP = {
    "with_mask": 0,
    "without_mask": 1,
    "mask_weared_incorrect": 2,
}

EPOCHS = 50
BATCH_SIZE = 16
IMG_SIZE = 640
MODEL_VARIANT = "yolo11n.pt"

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
RAW_IMAGES_DIR = BASE_DIR / "raw" / "images"
RAW_ANNOTS_DIR = BASE_DIR / "raw" / "annotations"
YAML_PATH = BASE_DIR / "mask.yaml"

random.seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# 1. Dataset Preparation — VOC XML → YOLO TXT
# ---------------------------------------------------------------------------
def convert_voc_to_yolo(xml_path: Path, output_dir: Path) -> bool:
    """Convert a single VOC XML annotation to YOLO format."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    if size is None:
        return False
    img_w = int(size.find("width").text)
    img_h = int(size.find("height").text)
    if img_w == 0 or img_h == 0:
        return False

    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASS_MAP:
            continue
        cls_id = CLASS_MAP[name]

        bbox = obj.find("bndbox")
        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)

        # Clamp to image bounds
        xmin = max(0, min(xmin, img_w))
        xmax = max(0, min(xmax, img_w))
        ymin = max(0, min(ymin, img_h))
        ymax = max(0, min(ymax, img_h))

        # Convert to YOLO format (center_x, center_y, width, height) normalized
        x_center = ((xmin + xmax) / 2.0) / img_w
        y_center = ((ymin + ymax) / 2.0) / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h

        lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")

    if not lines:
        return False

    stem = xml_path.stem
    out_path = output_dir / f"{stem}.txt"
    out_path.write_text("\n".join(lines))
    return True


def prepare_dataset():
    """Convert all annotations and split into train/val/test."""
    print("\n" + "=" * 60)
    print("STEP 1: Dataset Preparation")
    print("=" * 60)

    if not RAW_IMAGES_DIR.exists() or not RAW_ANNOTS_DIR.exists():
        print(
            f"\nERROR: Raw data not found.\n"
            f"  Expected images in:      {RAW_IMAGES_DIR}\n"
            f"  Expected annotations in: {RAW_ANNOTS_DIR}\n\n"
            f"Download the dataset from Kaggle:\n"
            f"  https://www.kaggle.com/datasets/andrewmvd/face-mask-detection\n\n"
            f"Extract so the layout is:\n"
            f"  raw/\n"
            f"    images/       (PNG files)\n"
            f"    annotations/  (XML files)\n"
        )
        sys.exit(1)

    # Temporary dir for converted labels
    tmp_labels = BASE_DIR / "_tmp_labels"
    tmp_labels.mkdir(exist_ok=True)

    xml_files = sorted(RAW_ANNOTS_DIR.glob("*.xml"))
    print(f"Found {len(xml_files)} XML annotations. Converting to YOLO format...")

    valid_stems = []
    for xml_path in tqdm(xml_files, desc="Converting"):
        if convert_voc_to_yolo(xml_path, tmp_labels):
            valid_stems.append(xml_path.stem)

    print(f"Successfully converted {len(valid_stems)} annotations.")

    # Match images to labels
    image_extensions = [".png", ".jpg", ".jpeg"]
    paired = []
    for stem in valid_stems:
        for ext in image_extensions:
            img_path = RAW_IMAGES_DIR / f"{stem}{ext}"
            if img_path.exists():
                paired.append((img_path, tmp_labels / f"{stem}.txt"))
                break

    print(f"Paired {len(paired)} image-label pairs.")

    # Shuffle and split
    random.shuffle(paired)
    n = len(paired)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    splits = {
        "train": paired[:n_train],
        "val": paired[n_train : n_train + n_val],
        "test": paired[n_train + n_val :],
    }

    # Create YOLO directory structure
    for split_name, items in splits.items():
        img_dir = DATASET_DIR / "images" / split_name
        lbl_dir = DATASET_DIR / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_src, lbl_src in items:
            shutil.copy2(img_src, img_dir / img_src.name)
            shutil.copy2(lbl_src, lbl_dir / lbl_src.name)

        print(f"  {split_name}: {len(items)} samples")

    # Clean up temp
    shutil.rmtree(tmp_labels)

    # Write / update mask.yaml with absolute path
    yaml_content = (
        f"path: {DATASET_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: {len(CLASS_MAP)}\n"
        f"names:\n"
    )
    for name, idx in sorted(CLASS_MAP.items(), key=lambda x: x[1]):
        yaml_content += f"  {idx}: {name}\n"
    YAML_PATH.write_text(yaml_content)
    print(f"\nDataset YAML written to: {YAML_PATH}")
    print("Dataset preparation complete!\n")


# ---------------------------------------------------------------------------
# 2. Model Training
# ---------------------------------------------------------------------------
def train_model():
    """Train YOLOv11n on the prepared dataset."""
    print("\n" + "=" * 60)
    print("STEP 2: Model Training")
    print("=" * 60)

    from ultralytics import YOLO

    model = YOLO(MODEL_VARIANT)
    print("\nModel summary:")
    model.info()

    results = model.train(
        data=str(YAML_PATH),
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMG_SIZE,
        patience=10,  # early stopping
        seed=SEED,
        project=str(BASE_DIR / "runs" / "detect"),
        name="train",
        exist_ok=True,
        verbose=True,
    )

    best_weights = BASE_DIR / "runs" / "detect" / "train" / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights: {best_weights}")
    return best_weights


# ---------------------------------------------------------------------------
# 3. Evaluation
# ---------------------------------------------------------------------------
def evaluate_model(weights_path: Path):
    """Evaluate the trained model on the test set."""
    print("\n" + "=" * 60)
    print("STEP 3: Evaluation on Test Set")
    print("=" * 60)

    from ultralytics import YOLO

    model = YOLO(str(weights_path))

    metrics = model.val(
        data=str(YAML_PATH),
        split="test",
        project=str(BASE_DIR / "runs" / "detect"),
        name="test_eval",
        exist_ok=True,
        verbose=True,
    )

    print("\n--- Test Set Metrics ---")
    print(f"  Precision:       {metrics.box.mp:.4f}")
    print(f"  Recall:          {metrics.box.mr:.4f}")
    print(f"  mAP@0.5:        {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95:   {metrics.box.map:.4f}")

    # Per-class metrics
    class_names = list(CLASS_MAP.keys())
    print("\n--- Per-Class Metrics ---")
    for i, name in enumerate(class_names):
        if i < len(metrics.box.p):
            p = metrics.box.p[i]
            r = metrics.box.r[i]
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
            ap50 = metrics.box.ap50[i]
            print(f"  {name:30s}  P={p:.3f}  R={r:.3f}  F1={f1:.3f}  AP@0.5={ap50:.3f}")

    print(f"\nEvaluation artifacts saved in: {BASE_DIR / 'runs' / 'detect' / 'test_eval'}")
    return metrics


# ---------------------------------------------------------------------------
# 4. Sample Predictions
# ---------------------------------------------------------------------------
def run_predictions(weights_path: Path, num_samples: int = 20):
    """Run predictions on sample test images and save visualizations."""
    print("\n" + "=" * 60)
    print("STEP 4: Sample Predictions")
    print("=" * 60)

    from ultralytics import YOLO

    model = YOLO(str(weights_path))

    test_images_dir = DATASET_DIR / "images" / "test"
    test_images = sorted(test_images_dir.glob("*.*"))

    if not test_images:
        print("No test images found!")
        return

    samples = test_images[:num_samples]
    print(f"Running predictions on {len(samples)} test images...")

    results = model.predict(
        source=[str(p) for p in samples],
        save=True,
        project=str(BASE_DIR / "runs" / "detect"),
        name="predict",
        exist_ok=True,
        conf=0.25,
    )

    print(f"Prediction images saved in: {BASE_DIR / 'runs' / 'detect' / 'predict'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  YOLOv11 Face Mask Detection Pipeline")
    print("=" * 60)

    # Step 1: Prepare dataset (skip if already done)
    if not (DATASET_DIR / "images" / "train").exists():
        prepare_dataset()
    else:
        print("\nDataset already prepared. Skipping Step 1.")

    # Step 2: Train
    best_weights = BASE_DIR / "runs" / "detect" / "train" / "weights" / "best.pt"
    if not best_weights.exists():
        best_weights = train_model()
    else:
        print(f"\nTrained weights found: {best_weights}. Skipping training.")

    # Step 3: Evaluate
    evaluate_model(best_weights)

    # Step 4: Predict
    run_predictions(best_weights)

    print("\n" + "=" * 60)
    print("  Pipeline Complete!")
    print("=" * 60)
    print(f"\nArtifacts in: {BASE_DIR / 'runs' / 'detect'}")
    print(f"  - Training:    runs/detect/train/")
    print(f"  - Evaluation:  runs/detect/test_eval/")
    print(f"  - Predictions: runs/detect/predict/")
    print(f"  - Best model:  runs/detect/train/weights/best.pt")


if __name__ == "__main__":
    main()

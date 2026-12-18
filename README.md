# YOLOv11 Face Mask Detection

Object detection system to classify faces as **with_mask**, **without_mask**, or **mask_weared_incorrect** using YOLOv11n.

## Dataset

[Face Mask Detection — Kaggle](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)

- 853 images with VOC XML annotations
- 3 classes: `with_mask`, `without_mask`, `mask_weared_incorrect`

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Download from [Kaggle](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) and extract so the layout is:

```
raw/
  images/         # PNG image files
  annotations/    # XML annotation files
```

### 3. Run the pipeline

```bash
python run_yolo11_mask.py
```

This single script handles everything:

1. **Dataset Preparation** — Converts VOC XML → YOLO TXT, splits into train (70%) / val (15%) / test (15%)
2. **Training** — Trains YOLOv11n for 50 epochs with early stopping (patience=10)
3. **Evaluation** — Computes precision, recall, F1, mAP@0.5, mAP@0.5:0.95 on the test set
4. **Predictions** — Saves annotated sample predictions from the test set

## Project Structure

```
.
├── run_yolo11_mask.py      # Main pipeline script
├── mask.yaml               # YOLO dataset configuration
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── raw/                    # Raw Kaggle dataset (you provide)
│   ├── images/
│   └── annotations/
├── dataset/                # Generated YOLO-format dataset
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
└── runs/detect/            # Training & evaluation artifacts
    ├── train/
    │   ├── weights/best.pt # Trained model weights
    │   ├── results.png     # Training curves
    │   └── ...
    ├── test_eval/
    │   ├── confusion_matrix.png
    │   ├── PR_curve.png
    │   └── ...
    └── predict/            # Sample prediction images
```

## Configuration

Edit the constants at the top of `run_yolo11_mask.py`:

| Parameter      | Default    | Description                     |
| -------------- | ---------- | ------------------------------- |
| `SEED`         | 42         | Random seed for reproducibility |
| `TRAIN_RATIO`  | 0.70       | Training split ratio            |
| `VAL_RATIO`    | 0.15       | Validation split ratio          |
| `TEST_RATIO`   | 0.15       | Test split ratio                |
| `EPOCHS`       | 50         | Max training epochs             |
| `BATCH_SIZE`   | 16         | Training batch size             |
| `IMG_SIZE`     | 640        | Input image size                |
| `MODEL_VARIANT`| yolo11n.pt | YOLOv11 nano (lightweight)      |

## Results

After training, check:

- **Training curves**: `runs/detect/train/results.png`
- **Confusion matrix**: `runs/detect/test_eval/confusion_matrix.png`
- **PR curve**: `runs/detect/test_eval/PR_curve.png`
- **Sample predictions**: `runs/detect/predict/`
- **Best weights**: `runs/detect/train/weights/best.pt`

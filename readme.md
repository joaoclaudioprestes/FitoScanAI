# FitoScanAI

Plant disease diagnosis system based on Transfer Learning, designed for mobile field use.

The model classifies diseases across 4 crops — citrus, corn, soybean, and sugarcane — from leaf images captured in the field.

## Dataset

| Attribute | Value |
|-----------|-------|
| Crops | Citrus, Corn, Soybean, Sugarcane |
| Classes | 49 diseases |
| Total images | 27,250 |
| Resolution | 224 × 224 px (RGB) |
| Split | 70% train / 15% val / 15% test |

The dataset is **heavily imbalanced** — class sizes range from 1 to 3,847 images. See `data/dataset_stats.json` for full per-class counts.

## Notebooks

| # | Notebook | Description |
|---|----------|-------------|
| 01 | `01_data_preparation` | Preprocess raw images (resize, RGB, normalize) — runs on Google Colab |
| 02 | `02_data_exploration` | EDA: list classes, count images, visualize distribution |
| 03 | `03_data_split` | Stratified 70/15/15 split into train/val/test |
| 04 | `04_data_augmentation` | Configure on-the-fly augmentation pipeline |
| 05 | `05_dataset_statistics` | Compute and export dataset stats to JSON |
| 06 | `06_model_baseline` | Train MobileNetV2 baseline, evaluate with confusion matrix |

## Results (Baseline)

| Metric | Value |
|--------|-------|
| Model | MobileNetV2 (frozen base + Dense head) |
| Val accuracy | ~89.7% |
| Epochs | 20 |
| Parameters trained | ~21K of 2.28M total |

## Setup

```bash
uv sync
```

Requires Python 3.13+. Main dependencies: TensorFlow, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn.

## Project Structure

```
FitoScanAI/
├── notebooks/          # Jupyter notebooks (pipeline)
├── data/               # Datasets — not committed (gitignored)
│   ├── raw/
│   └── processed/
├── models/             # Trained weights — not committed (gitignored)
│   ├── base/
│   ├── distilled/
│   ├── pruned/
│   └── quantized/
├── results/            # Generated outputs — not committed (gitignored)
├── pyproject.toml
└── uv.lock
```

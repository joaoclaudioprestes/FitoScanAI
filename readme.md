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

Class label convention: `<crop>__<disease>` (e.g. `sugarcane__ferrugem`), lowercase, ASCII, underscores.

## Notebooks

All notebooks run on **Google Colab** with the dataset on Google Drive under
`MyDrive/TCC/` (adjust the `ROOT` constant in the config cell if your folder
differs). Run in order; each notebook's config cell is identical.

| # | Notebook | Description |
|---|----------|-------------|
| 01 | `01_data_preparation` | Read originals from `datasets/`, resize to 224×224 RGB, write `data/raw/<crop>/<disease>/` |
| 02 | `02_data_exploration` | EDA: list classes, count images, plot distribution |
| 03 | `03_data_split` | Stratified 70/15/15 split → `data/processed/<split>/<crop>__<disease>/` |
| 04 | `04_data_augmentation` | Visualize the training augmentation pipeline |
| 05 | `05_dataset_statistics` | Consolidate counts, export `data/dataset_stats.json` |
| 06 | `06_model_baseline` | Train MobileNetV2 (head + fine-tuning, class weights), export model/history |
| 07 | `07_baseline_profiling` | Baseline accuracy **and** cost: F1 macro, size, FLOPs, latency → `results/` |
| 08 | `08_pruning` | Magnitude pruning (50/70/80% sparsity) + fine-tuning |
| 09 | `09_quantization` | Post-training (dynamic / float16 / int8) + QAT |
| 10 | `10_distillation` | Knowledge distillation: MobileNetV2 α=1.0 teacher → α=0.35 student |

`notebooks/fitoscan_utils.py` holds shared helpers for notebooks 07–10 — copy it
to `MyDrive/TCC/` so Colab can import it.

## Results (Baseline)

Populated by `07_baseline_profiling` (`results/baseline_metrics.json`). First row
of `results/compression_comparison.json`, the comparison table for Chapter 4.

## Setup

```bash
uv sync
```

Requires Python 3.13+. Main dependencies: TensorFlow, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn.

## Project Structure

Repo holds only notebooks and docs. Data, models and results live on Google
Drive (`MyDrive/TCC/`):

```
MyDrive/TCC/
├── datasets/           # original datasets, one folder per crop (input to notebook 01)
├── data/
│   ├── raw/            # <crop>/<disease>/*.png  — notebook 01
│   ├── processed/      # <split>/<crop>__<disease>/*.png  — notebook 03
│   └── dataset_stats.json
├── models/
│   ├── base/           # mobilenetv2_baseline.keras, class_indices.json, *.tflite
│   ├── pruned/
│   ├── quantized/
│   └── distilled/
└── results/            # metrics JSON, comparison table, figures
```

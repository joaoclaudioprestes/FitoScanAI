# FitoScanAI

Plant disease diagnosis system based on Transfer Learning, designed for mobile field use.

The model classifies diseases across 3 crops — corn, soybean, and sugarcane — from leaf images captured in the field.

## Dataset

| Attribute | Value |
|-----------|-------|
| Crops | Corn, Soybean, Sugarcane |
| Classes | 19 (cut: < 150 images dropped; healthy kept down to 30; 2 duplicate folders dropped) |
| Total images | 30,988 |
| Resolution | 224 × 224 px (RGB) |
| Split | 70% train / 15% val / 15% test |

The dataset is **imbalanced** — class sizes range from 157 to 4,096 images. See `data/dataset_stats.json` for full per-class counts.

**Known limitation — no healthy sugarcane class.** `sugarcane__healthy` has
only 5 images, below `MIN_HEALTHY_IMAGES = 30`, and is dropped. The model
cannot answer "healthy" for sugarcane: a healthy sugarcane leaf is always
assigned some disease.

**Duplicate folders.** PDDB ships two pairs of folders with byte-identical
images (`DUPLICATE_CLASSES`): `soybean__bacterial_blight` =
`soybean__bacterial_growth` (3,847 photos) and 1,239 of the 1,262
`soybean__brown_spot` photos are also in `soybean__septoria`. One class of
each pair is kept. Which label is correct for the brown spot/septoria photos
is unknown — `soybean__brown_spot` is the weakest class (F1 ≈ 0.73).

**Leakage.** Notebook 03 groups files by origin before splitting: same
original filename stem **or** near-duplicate image (dHash candidate confirmed
by a 32×32 thumbnail diff). This catches ~455 copies, mostly in
`corn__gray_leaf_spot` (~42% of the class are the same photo under two names,
merged from two sources). It does **not** catch different photos of the same
plant — PDDB filenames carry no plant id. 2 photos also appear under two
final classes (`corn__gray_leaf_spot` / `corn__northern_leaf_blight`).

Class label convention: `<crop>__<disease>` (e.g. `sugarcane__ferrugem`), lowercase, ASCII, underscores.

## Notebooks

All notebooks run **locally** against `data/` at the repo root (`ROOT` resolves
to the repo whether Jupyter starts in `notebooks/` or at the root). Put the
original datasets in `data/datasets/`. Run in order; each notebook's config
cell is identical.

| # | Notebook | Description |
|---|----------|-------------|
| 01 | `01_data_preparation` | Read originals from `data/datasets/`, apply the min-images/keep-healthy cut, resize to 224×224 RGB, write `data/raw/<crop>/<disease>/` |
| 02 | `02_data_exploration` | EDA over the **original** `data/datasets/`: count classes, simulate the cut, plot distribution (run it before 01 to pick the threshold) |
| 03 | `03_data_split` | Origin-grouped, stratified 70/15/15 split → `data/processed/<split>/<crop>__<disease>/` |
| 04 | `04_data_augmentation` | Visualize the training augmentation pipeline |
| 05 | `05_dataset_statistics` | Consolidate counts, export `data/dataset_stats.json` |
| 06 | `06_model_baseline` | Train MobileNetV2 (head + fine-tuning, class weights), export model/history |
| 07 | `07_baseline_profiling` | Baseline accuracy **and** cost: F1 macro, size, FLOPs, latency → `results/` |
| 08 | `08_pruning` | Magnitude pruning (50/70/80% sparsity) + fine-tuning, with a 0% control |
| 09 | `09_quantization` | Post-training (dynamic / float16 / int8) + QAT, with a fine-tune control |
| 10 | `10_distillation` | Knowledge distillation: MobileNetV2 α=1.0 teacher → α=0.35 student, with a no-teacher control |

### Reading the comparison table

`results/compression_comparison.json` has one row per model, all evaluated as
`.tflite` on the same test set:

- `acc_ci95` — 95% bootstrap interval of the accuracy (1,000 resamples).
- `mcnemar_p_vs_baseline` — exact McNemar p-value against the baseline's
  predictions (`results/preds/*.npy`). p > 0.05: no evidence of a difference.
- `size_gzip_mb` — compressed size (app download). The only place pruning's
  zeros turn into a size gain; TFLite stores a zero like any other float.
- `latency_tflite_ms` — mean of 100 runs, **1 thread, on the development
  machine's CPU**, not a phone. XNNPACK does not accelerate dynamic-range or
  float16 models, so they come out *slower* than fp32; int8/QAT are the fast
  ones. Unstructured sparsity is not accelerated either.

Every compression method except PTQ trains for extra epochs, so it is compared
against a control trained the same way without the method:

| method | row | control |
|---|---|---|
| pruning | `pruned_50/70/80` | `pruned_0` |
| QAT | `quant_qat` | `control_ft3_fp32` |
| distillation | `distilled_a035_fp32` | `student_a035_no_kd_fp32` |

Single run, single seed: differences inside the CI overlap are noise.

Notebooks 07–10 carry an **identical inlined helper cell** (generators, tflite
export/eval, FLOPs, latency, comparison table) — there is no importable module,
so each notebook runs standalone. Keep the four copies in sync.

### Figures

Every notebook that plots applies the same style block (`# Default figure style` →
`PALETTE`): DejaVu Sans, full box, grey for a single series and the categorical
palette for multiple ones, no title (the caption lives in the document). All
figures are saved at `dpi=150, bbox_inches='tight'`; a figure that is only
shown on screen never reaches the document.

Destination follows what the figure describes:

| folder | figures | chapter |
|--------|---------|---------|
| `imagens/` | dataset: `figura-corte-escopo`, `figura-classes-desbalanceamento`, `figura-distribuicao-culturas`, `figura-distribuicao-splits`, `figura-augmentation-exemplo` | 3 |
| `results/` | results: `baseline_accuracy`, `baseline_loss`, `baseline_confusion_matrix` | 4 |

`tests/test_notebooks.py` enforces the shared style block and that each
plotting notebook exports to disk.

Notebook 03 hardlinks `data/raw` into `data/processed` (falls back to a copy
across disks), so the split costs no extra disk space.

### Keras 2 vs Keras 3

Notebooks 04 and 06–10 import **`tf_keras`**, not `tf.keras`. On TF ≥ 2.16
`tf.keras` is Keras 3, and `tensorflow-model-optimization` (pruning, QAT) only
speaks the Keras 2 API — it rejects every Keras 3 model. `TF_USE_LEGACY_KERAS=1`
does **not** help on TF 2.21: it no longer redirects `tf.keras`. A `.keras` file
written by Keras 3 also fails to load under `tf_keras`, so the whole 06→10 chain
has to stay on the same Keras. Each of those notebooks installs it with
`!pip install -q tf-keras`.

`tfmot.quantization.keras.quantize_model` additionally refuses a model with a
nested `Model` inside it, which is exactly the baseline's shape
(`Sequential([MobileNetV2, …])`) — notebook 09 calls `flatten_model()` first.
Pruning (08) uses it too, so `clone_model` can wrap individual layers.

## Results (Baseline)

Populated by `07_baseline_profiling` (`results/baseline_metrics.json`). First row
of `results/compression_comparison.json`, the comparison table for Chapter 4.

## Setup

```bash
uv sync
```

Requires Python 3.12+ (`.python-version` pins 3.12). Main dependencies:
TensorFlow, tf-keras, tensorflow-model-optimization, NumPy, Pandas,
scikit-learn, Matplotlib, Seaborn.

## Project Structure

Data, models and results live in the repo root, all git-ignored:

```
FitoScanAI/
├── data/
│   ├── datasets/       # original datasets, one folder per crop (input to notebook 01)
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

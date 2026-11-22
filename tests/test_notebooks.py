"""FitoScanAI notebook checks.

Runs in seconds with no GPU, Google Drive or TensorFlow: builds a synthetic
`data/datasets/` in a temp dir and executes the real cells of notebooks
01 -> 02 -> 03 -> 05 in sequence.

Notebooks 04 and 06-10 are not executed (they need TensorFlow and training);
only checks that their cells compile and shared blocks have not diverged.

    uv run pytest tests/ -v        # with pytest installed
    python tests/test_notebooks.py # no framework needed
"""

import ast
import json
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display in CI

import numpy as np
from PIL import Image

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"

# Notebooks executed end to end, in order.
CHAIN = [
    "01_data_preparation.ipynb",
    "02_data_exploration.ipynb",
    "03_data_split.ipynb",
    "05_dataset_statistics.ipynb",
]

# Notebooks sharing the inlined helper block.
WITH_HELPERS = [
    "07_baseline_profiling.ipynb",
    "08_pruning.ipynb",
    "09_quantization.ipynb",
    "10_distillation.ipynb",
]

# Notebooks that produce TCC figures.
WITH_PLOTS = [
    "02_data_exploration.ipynb",
    "04_data_augmentation.ipynb",
    "05_dataset_statistics.ipynb",
    "06_model_baseline.ipynb",
    "07_baseline_profiling.ipynb",
]

ALL = sorted(p.name for p in NOTEBOOKS.glob("*.ipynb"))


# --------------------------------------------------------------------------
# notebook reading
# --------------------------------------------------------------------------
def code_cells(name):
    nb = json.loads((NOTEBOOKS / name).read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def runnable_cells(name):
    """Code cells minus Colab-only ones."""
    return [
        c
        for c in code_cells(name)
        if "google.colab" not in c and "!pip install" not in c
    ]


def block(name, marker):
    """First cell of `name` containing `marker`, or None."""
    return next((c for c in code_cells(name) if marker in c), None)


# --------------------------------------------------------------------------
# static checks - all 10 notebooks, nothing executed
# --------------------------------------------------------------------------
def test_cells_compile():
    """Every code cell is valid Python."""
    for name in ALL:
        for i, src in enumerate(code_cells(name)):
            if src.lstrip().startswith("!") or "!pip install" in src:
                continue  # Colab shell magic
            try:
                ast.parse(src)
            except SyntaxError as e:
                raise AssertionError(f"{name} cell {i}: {e}") from e


def test_config_identical():
    """The config block is byte-identical in all 10 notebooks.

    Single source of truth for ROOT, SEED, IMG_SIZE and the scope cut; if it
    diverges, notebooks silently read different data.
    """
    blocks = {name: block(name, "MIN_IMAGES_PER_CLASS") for name in ALL}
    missing = [n for n, b in blocks.items() if b is None]
    assert not missing, f"no config cell: {missing}"
    distinct = set(blocks.values())
    assert len(distinct) == 1, (
        f"{len(distinct)} different config versions across {len(ALL)} notebooks"
    )


def test_helpers_identical():
    """The helper block is byte-identical in notebooks 07-10.

    Inlined on purpose (Colab can't import a repo module), so every fix must
    be copied to all four.
    """
    blocks = {name: block(name, "def tflite_quality") for name in WITH_HELPERS}
    missing = [n for n, b in blocks.items() if b is None]
    assert not missing, f"no helper block: {missing}"
    distinct = set(blocks.values())
    assert len(distinct) == 1, (
        f"{len(distinct)} different helper versions in {WITH_HELPERS}"
    )


def test_no_implicit_tf_keras():
    """Models go through `tf_keras`, never `tf.keras`.

    On TF >= 2.16 `tf.keras` is Keras 3, which tensorflow-model-optimization
    rejects, and a Keras 3 .keras file won't load in tf_keras - the whole
    06->10 chain must stay on one Keras.
    """
    for name in ALL:
        for i, src in enumerate(code_cells(name)):
            for line in src.splitlines():
                if "tf.keras" in line and not line.lstrip().startswith("#"):
                    raise AssertionError(f"{name} cell {i}: tf.keras in {line.strip()!r}")


def test_plot_style_identical():
    """Every plotting notebook applies the same style block.

    All figures go into one document; mismatched fonts, borders or palettes
    show. The block runs from "# Default figure style" to PALETTE.
    """
    blocks = {}
    for name in WITH_PLOTS:
        src = block(name, "plt.rcParams.update")
        assert src is not None, f"{name} plots without the default style"
        start = src.index("# Default figure style")
        end = re.search(r"PALETTE = \[[^\]]*\]", src)
        assert end is not None, f"{name}: style block without PALETTE"
        blocks[name] = src[start : end.end()]

    distinct = set(blocks.values())
    assert len(distinct) == 1, f"{len(distinct)} different style versions in {WITH_PLOTS}"


def test_figures_are_saved():
    """A figure only shown on screen never reaches the TCC."""
    for name in WITH_PLOTS:
        src = "\n".join(code_cells(name))
        assert "savefig(" in src, f"{name} plots but never calls savefig"


# --------------------------------------------------------------------------
# synthetic dataset
# --------------------------------------------------------------------------
# Classes chosen to hit every branch of the scope cut.
SYNTHETIC_CLASSES = {
    ("corn", "rust"): 160,  # above threshold -> kept
    ("corn", "folha sa"): 40,  # healthy below threshold, above MIN_HEALTHY -> kept
    ("sugarcane", "folha sa"): 5,  # healthy below MIN_HEALTHY_IMAGES -> dropped
    ("soybean", "septoria"): 160,  # in DUPLICATE_CLASSES -> dropped
    ("soybean", "spot"): 170,  # above threshold -> kept
    ("soybean", "rare"): 12,  # below threshold -> dropped
    ("sugarcane", "rust"): 155,  # above threshold -> kept
    ("citrus", "canker"): 20,  # not in CROPS -> ignored
}
KEPT = [
    "corn__folha_sa",
    "corn__rust",
    "soybean__spot",
    "sugarcane__rust",
]
TOTAL_KEPT = 160 + 40 + 170 + 155


def build_datasets(root):
    """Create `data/datasets/<crop>/<disease>/*.jpg` with low-entropy images.

    Half the files use a space in the name and half an underscore ("plant
    0007.jpg" and "plant_0007.jpg"). Both slug to the same stem in notebook 01,
    so they share an origin group - which makes notebook 03 exercise the
    grouped split instead of the per-image fallback.
    """
    for (crop, disease), n in SYNTHETIC_CLASSES.items():
        d = root / "data" / "datasets" / crop / disease
        d.mkdir(parents=True)
        for i in range(n):
            # Random 12x16 blocks upscaled: small PNGs, each with its own dHash
            # (a shared gradient would collapse into one near-duplicate group).
            rng = np.random.default_rng(i)
            a = rng.integers(0, 256, (12, 16, 3), dtype="uint8")
            a = a.repeat(10, axis=0).repeat(10, axis=1)
            sep = " " if i % 2 == 0 else "_"
            Image.fromarray(a).save(d / f"plant{sep}{i // 2:04d}.jpg", quality=85)
            # AppleDouble file macOS writes on FAT/exFAT drives: not an image
            (d / f"._plant{sep}{i // 2:04d}.jpg").write_bytes(b"\x00\x05\x16\x07")


def run_notebook(name, root):
    """Execute `name`'s cells with ROOT pointing at the temp dir.

    Returns the resulting namespace to inspect notebook variables.
    """
    ns = {}
    real_root = "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()"
    for i, src in enumerate(runnable_cells(name)):
        # Without this, a changed config line would make the test write to the real data/.
        assert "ROOT = " not in src or real_root in src, (
            f"{name}: ROOT line changed, update real_root in run_notebook()")
        src = src.replace(real_root, f"ROOT = Path({str(root)!r})")
        try:
            exec(compile(src, f"{name}[{i}]", "exec"), ns)
        except Exception as e:
            raise AssertionError(f"{name} cell {i} failed: {type(e).__name__}: {e}") from e
    return ns


# --------------------------------------------------------------------------
# unit - guard the two bugs already seen
# --------------------------------------------------------------------------
def nb03_definitions():
    """Namespace with only notebook 03's pure functions.

    Runs the config, constants and definitions cells - none touch disk, so no
    dataset or notebook 01 run is needed.
    """
    ns = {}
    for marker in ("MIN_IMAGES_PER_CLASS", "RATIOS = ", "def origin_key"):
        src = block("03_data_split.ipynb", marker)
        assert src is not None, f"cell with {marker!r} missing from notebook 03"
        exec(compile(src, f"03[{marker}]", "exec"), ns)
    return ns


def test_origin_key_keeps_stem_with_double_underscore():
    """The original stem may contain '__' and still be a distinct origin.

    The old version took the last split('__') piece, so 'dsc__0042' and
    'other__0042' both became '0042' and unrelated files shared a group.
    """
    origin_key = nb03_definitions()["origin_key"]
    label = "corn__rust"
    assert origin_key(f"{label}__00000__photo_a.png", label) == "photo_a"
    assert origin_key(f"{label}__00001__photo_a.png", label) == "photo_a"
    assert origin_key(f"{label}__00002__dsc__0042.png", label) == "dsc__0042"
    assert origin_key(f"{label}__00003__other__0042.png", label) == "other__0042"
    # a file outside notebook 01's pattern is its own group
    assert origin_key("no_pattern.png", label) == "no_pattern"


def test_split_never_empties_val_or_test():
    """A class with >= 3 images always ends with non-empty val and test.

    Checking `quotas()` is not enough: it applies max(..., 1) on return, so it
    reports positive quotas even if the internal guard is gone. The split
    result is what matters.

    Sweeps random group layouts because the original bug depended on sizes: the
    old allocator only emptied test when a group started just below the train
    quota and overflowed it.
    """
    ns = nb03_definitions()
    split_by_group = ns["split_by_group"]
    split_by_image = ns["split_by_image"]
    limit = ns["GROUP_DOMINANCE_LIMIT"]
    rng = random.Random(0)

    grouped = per_image = 0
    for _ in range(3000):
        groups = {
            f"g{i}": [f"g{i}_{j}.png" for j in range(rng.randint(1, 12))]
            for i in range(rng.randint(1, 40))
        }
        images = [f for v in groups.values() for f in v]
        n = len(images)
        if n < 3:
            continue

        # same dispatch rule as notebook 03
        if max(len(v) for v in groups.values()) / n >= limit:
            parts = split_by_image(images, n)
            per_image += 1
        else:
            parts = split_by_group(groups, n)
            grouped += 1
            # an origin group never spans splits
            for key, files in groups.items():
                targets = {s for s, fs in parts.items() if set(fs) & set(files)}
                assert len(targets) == 1, f"{key} split across {targets}"

        assert parts["val"], f"empty val with n={n}, {len(groups)} groups"
        assert parts["test"], f"empty test with n={n}, {len(groups)} groups"
        assert parts["train"], f"empty train with n={n}, {len(groups)} groups"

        everything = [f for v in parts.values() for f in v]
        assert sorted(everything) == sorted(images), "image lost or duplicated in split"

    # if the sweep only hits one path, the test covers less than it seems
    assert grouped > 100, f"only {grouped} grouped cases"
    assert per_image > 10, f"only {per_image} per-image fallback cases"


def test_near_duplicate_joins_same_group():
    """The same photo under another name, lightly re-encoded, is one group.

    PDDB names carry no plant id: without dHash, copies of the same leaf went
    to both train and test and inflated accuracy.
    """
    ns = nb03_definitions()
    label = "corn__rust"
    tmp = Path(tempfile.mkdtemp())
    try:
        rng = np.random.default_rng(0)
        photos = [rng.integers(0, 256, (12, 16, 3), dtype="uint8").repeat(14, 0).repeat(14, 1)
                  for _ in range(3)]
        names = []
        for i, (a, stem) in enumerate([(photos[0], "a"), (photos[1], "b"),
                                       (photos[2], "c"), (photos[0], "copy_of_a")]):
            name = f"{label}__{i:05d}__{stem}.png"
            if stem == "copy_of_a":  # lossy re-encode of the same photo
                Image.fromarray(a).save(tmp / "x.jpg", quality=70)
                a = np.asarray(Image.open(tmp / "x.jpg"))
            Image.fromarray(a).save(tmp / name)
            names.append(name)
        groups = sorted(sorted(v) for v in ns["group_images"](tmp, names, label).values())
        assert groups == sorted([[names[0], names[3]], [names[1]], [names[2]]]), groups
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------
# integration - the whole data chain
# --------------------------------------------------------------------------
def test_chain_01_02_03_05():
    """Run 01 -> 02 -> 03 -> 05 and check each stage's output."""
    tmp = Path(tempfile.mkdtemp())
    try:
        build_datasets(tmp)
        ns = {name: run_notebook(name, tmp) for name in CHAIN[:1]}

        # ---- 01: scope cut and conversion ----
        raw = tmp / "data" / "raw"
        classes = sorted(f"{p.parent.name}__{p.name}" for p in raw.glob("*/*") if p.is_dir())
        assert classes == KEPT, classes
        assert not (raw / "citrus").exists(), "crop outside CROPS was written"
        assert not (raw / "soybean" / "rare").exists(), "class below threshold was written"
        assert sum(1 for _ in raw.glob("*/*/*")) == TOTAL_KEPT

        sample = next(iter(sorted((raw / "corn" / "rust").glob("*"))))
        with Image.open(sample) as im:
            assert im.size == (224, 224), im.size
            assert im.mode == "RGB", im.mode

        # resume: a second run reconverts nothing
        mtimes = {p: p.stat().st_mtime_ns for p in raw.glob("*/*/*")}
        rerun = run_notebook("01_data_preparation.ipynb", tmp)
        assert rerun["jobs"] == [], f"{len(rerun['jobs'])} files needlessly reconverted"
        assert rerun["n_already_converted"] == TOTAL_KEPT
        assert all(p.stat().st_mtime_ns == m for p, m in mtimes.items()), "file rewritten"

        # resume completes an interrupted run
        missing = sorted((raw / "corn" / "rust").glob("*"))[:7]
        for p in missing:
            p.unlink()
        partial = run_notebook("01_data_preparation.ipynb", tmp)
        assert len(partial["jobs"]) == 7, len(partial["jobs"])
        assert sum(1 for _ in raw.glob("*/*/*")) == TOTAL_KEPT, "did not complete"

        # ---- 02: simulates the cut over datasets/ (pre-cut) ----
        ns["02"] = run_notebook("02_data_exploration.ipynb", tmp)
        df = ns["02"]["df"]
        assert set(df.status) == {"kept", "dropped"}, (
            "the cut simulation must show both statuses - only \"kept\" means "
            "the notebook went back to reading data/raw (already cut)"
        )
        assert sorted(df[df.status == "kept"].label) == KEPT
        assert sorted(df[df.status == "dropped"].label) == [
            "soybean__rare", "soybean__septoria", "sugarcane__folha_sa"]

        figure = tmp / "imagens" / "figura-corte-escopo.png"
        assert figure.exists(), "nb02 did not save the cut figure"
        assert figure.stat().st_size > 1000, "nb02 figure is empty"

        # ---- 03: split ----
        ns["03"] = run_notebook("03_data_split.ipynb", tmp)
        summary = ns["03"]["summary"]
        per_class = ns["03"]["per_class_summary"]
        strategies = ns["03"]["strategy_by_class"]

        assert sum(summary.values()) == TOTAL_KEPT, summary
        empty = [l for l, c in per_class.items() if c["val"] == 0 or c["test"] == 0]
        assert not empty, f"class without val or test: {empty}"

        proc = tmp / "data" / "processed"
        for split in ("train", "val", "test"):
            assert sorted(p.name for p in (proc / split).iterdir()) == KEPT

        # no file in more than one split
        where = {}
        for split in ("train", "val", "test"):
            for p in (proc / split).glob("*/*"):
                key = (p.parent.name, p.name)
                assert key not in where, f"{key} in {where.get(key)} and {split}"
                where[key] = split
        assert len(where) == TOTAL_KEPT

        # core invariant: an origin group never spans splits
        origin_key = ns["03"]["origin_key"]
        grouped = [l for l, s in strategies.items() if s == "origin"]
        assert grouped, "no class used the grouped split - the test covered nothing"
        for label in grouped:
            splits_by_origin = {}
            for (cls, fname), split in where.items():
                if cls != label:
                    continue
                splits_by_origin.setdefault(origin_key(fname, label), set()).add(split)
            broken = {k: v for k, v in splits_by_origin.items() if len(v) > 1}
            assert not broken, f"{label}: origin split across splits: {broken}"

        # ---- 05: statistics ----
        ns["05"] = run_notebook("05_dataset_statistics.ipynb", tmp)
        stats = json.loads((tmp / "data" / "dataset_stats.json").read_text())
        assert stats["total_images"] == TOTAL_KEPT, stats["total_images"]
        assert stats["total_classes"] == len(KEPT)
        assert sorted(stats["class_names"]) == KEPT
        assert sum(stats["split_totals"].values()) == TOTAL_KEPT, stats["split_totals"]
        assert stats["image_size"] == [224, 224], stats["image_size"]

        for figure in (
            "figura-classes-desbalanceamento.png",
            "figura-distribuicao-culturas.png",
            "figura-distribuicao-splits.png",
        ):
            path = tmp / "imagens" / figure
            assert path.exists(), f"nb05 did not save {figure}"
            assert path.stat().st_size > 1000, f"{figure} is empty"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [(n, o) for n, o in sorted(globals().items()) if n.startswith("test_") and callable(o)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except Exception as e:
            failures += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)

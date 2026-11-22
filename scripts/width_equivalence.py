"""Paired accuracy difference between the 0.35 student without distillation and
the QAT control (MobileNetV2 1.0), with a paired bootstrap CI, plus metrics
without test images of unknown origin. Uses saved predictions only."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from tf_keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / 'data/processed/test'
g = ImageDataGenerator().flow_from_directory(TEST, shuffle=False, batch_size=1)
y = np.array(g.classes)
files = [f.replace('\\', '/') for f in g.filenames]
outside = set((ROOT / 'results/test_outside_pddb.txt').read_text().split())
out = np.array([f in outside for f in files])
# external images not in PlantVillage format (256x256 original) = unknown origin
from pddb_provenance_map import MAP, out_stem  # noqa: E402
sizes = {}
for cls, (folder, _) in MAP.items():
    for f in (ROOT / 'data/datasets' / folder).iterdir():
        if not f.name.startswith('.'):
            with Image.open(f) as im:
                sizes[(cls, out_stem(f.name))] = im.size
def orig_size(f):
    cls, n = f.split('/')
    return sizes[(cls, Path(n).stem[len(cls) + 9:])]  # <cls>__<00000>__<stem>
unknown = np.array([o and orig_size(f) != (256, 256) for f, o in zip(files, out)])

P = ROOT / 'results/preds'
a = np.load(P / 'student_a035_no_kd_fp32.npy') == y
b = np.load(P / 'control_ft3_fp32.npy') == y
base = np.load(P / 'baseline_mobilenetv2.npy') == y
rng = np.random.default_rng(42)

def diff_ci(m, n_boot=10_000):
    d = a[m].astype(float) - b[m].astype(float)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    boots = d[idx].mean(1) * 100
    return {'n': int(m.sum()), 'delta_pp': float(d.mean() * 100),
            'ci95_pp': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            'ci90_pp': [float(np.percentile(boots, 5)), float(np.percentile(boots, 95))]}

res = {'n_unknown_test': int(unknown.sum()),
       'all': diff_ci(np.ones_like(y, bool)),
       'pddb': diff_ci(~out),
       'without_unknown': {'acc_student': float(a[~unknown].mean()), 'acc_control_qat': float(b[~unknown].mean()),
                           'acc_baseline': float(base[~unknown].mean()), 'acc_student_unknown_only': float(a[unknown].mean())}}
# smallest symmetric margin where a 5% TOST declares equivalence (90% CI within +-margin)
for k in ('all', 'pddb'):
    res[k]['tost_min_margin_pp'] = float(max(map(abs, res[k]['ci90_pp'])))
(ROOT / 'results/width_equivalence.json').write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
assert res['n_unknown_test'] == 29, res['n_unknown_test']  # 1142 external - 1113 at 256x256

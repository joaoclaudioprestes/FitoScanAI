"""Extra analyses of the selected model (0.35 student without distillation, fp32),
weights untouched:
1. per-class test metrics;
2. temperature calibration (one scalar fit on val) and threshold effects;
3. out-of-training images: PDDB classes dropped by the cut and healthy sugarcane;
4. occlusion maps (same method as the app) for healthy soybean from both sources.
Outputs in results/selected_*.json and the occlusion figure."""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import classification_report

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/distilled/mobilenetv2_student_a035_no_kd_fp32.tflite'
THRESHOLD = 0.45  # Agroveo's MIN_CONFIDENCE
OOD = {  # original dataset classes absent from the model (no mixes with known classes)
    'corn': ['Anthracnose', 'Bushy stunt', 'Diplodia leaf streak', 'Scab'],
    'soybean': ['Anthracnose', 'Cercospora Leaf Blight', 'Charcoal Rot', 'Downy mildew',
                'Myrothecium leaf spot', 'Phytophtora rot', 'Rhizoctonia aerial blight', 'Southern blight'],
    'sugarcane': ['Healthy'],
}

it = tf.lite.Interpreter(model_path=str(MODEL), num_threads=8)
it.allocate_tensors()
INP, OUT = it.get_input_details()[0], it.get_output_details()[0]
_idx = json.loads((ROOT / 'models/base/class_indices.json').read_text())
names = sorted(_idx, key=_idx.get)


def load(path):
    """Same preprocessing as notebook 01 (LANCZOS to 224) and training (/255)."""
    with Image.open(path) as img:
        img.draft('RGB', (224, 224))
        return np.asarray(img.convert('RGB').resize((224, 224), Image.LANCZOS), dtype=np.float32) / 255.0


def probs(x):
    it.set_tensor(INP['index'], x[None])
    it.invoke()
    return it.get_tensor(OUT['index'])[0]


def split_probs(split):
    files, ys, ps = [], [], []
    for ci, c in enumerate(names):
        for f in sorted((ROOT / 'data/processed' / split / c).iterdir()):
            if f.name.startswith('.'):
                continue
            x = np.asarray(Image.open(f).convert('RGB'), dtype=np.float32) / 255.0
            files.append(f'{c}/{f.name}'); ys.append(ci); ps.append(probs(x))
    return files, np.array(ys), np.array(ps)


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def scale(p, T):
    z = np.log(np.clip(p, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def threshold_stats(p, y, t):
    conf, err = p.max(1), p.argmax(1) != y
    keep = conf >= t
    return {'threshold': t, 'retained_pct': 100 * keep.mean(), 'errors': int(err.sum()),
            'errors_filtered': int((err & ~keep).sum()), 'acc_retained_pct': 100 * (~err[keep]).mean()}


# 1. per-class test metrics
_, yt, pt = split_probs('test')
rep = classification_report(yt, pt.argmax(1), target_names=names, output_dict=True, zero_division=0)
per_class = {c: {k: rep[c][k] for k in ('precision', 'recall', 'f1-score', 'support')} for c in names}
(ROOT / 'results/selected_per_class.json').write_text(json.dumps(per_class, indent=2))

# 2. temperature calibration fit on val
_, yv, pv = split_probs('val')
T = float(minimize_scalar(lambda t: nll(scale(pv, t), yv), bounds=(0.05, 10), method='bounded').x)
pt_cal, pv_cal = scale(pt, T), scale(pv, T)
# threshold that filters at least half the errors on calibrated val
cands = np.round(np.arange(0.40, 0.996, 0.01), 2)
t_half = next(float(t) for t in cands
              if threshold_stats(pv_cal, yv, t)['errors_filtered'] >= 0.5 * (pv_cal.argmax(1) != yv).sum())
calib = {'temperature': T,
         'ece_test_before': ece(pt, yt), 'ece_test_after': ece(pt_cal, yt),
         'nll_test_before': nll(pt, yt), 'nll_test_after': nll(pt_cal, yt),
         'test_045_uncalibrated': threshold_stats(pt, yt, THRESHOLD),
         'test_045_calibrated': threshold_stats(pt_cal, yt, THRESHOLD),
         'threshold_half_errors_on_val': t_half,
         'test_at_that_threshold_calibrated': threshold_stats(pt_cal, yt, t_half)}
(ROOT / 'results/selected_calibration.json').write_text(json.dumps(calib, indent=2))

# 3. out-of-training images
ood_rows = []
for crop, classes in OOD.items():
    for c in classes:
        for f in sorted((ROOT / 'data/datasets' / crop / c).iterdir()):
            if f.name.startswith('.'):
                continue
            p = probs(load(f))
            k = int(p.argmax())
            ood_rows.append({'crop': crop, 'class': c, 'file': f.name, 'pred': names[k], 'conf': float(p[k]),
                             'conf_cal': float(scale(p[None], T)[0].max())})
conf = np.array([r['conf'] for r in ood_rows])
conf_cal = np.array([r['conf_cal'] for r in ood_rows])
ood = {'n': len(ood_rows),
       'pred_same_crop_pct': 100 * np.mean([r['pred'].startswith(r['crop'] + '__') for r in ood_rows]),
       'inconclusive_at_045_pct': 100 * float((conf < THRESHOLD).mean()),
       'inconclusive_at_t_half_calibrated_pct': 100 * float((conf_cal < t_half).mean()),
       'median_conf': float(np.median(conf)),
       'in_dist_test_below_045_pct': 100 * float((pt.max(1) < THRESHOLD).mean()),
       'sugarcane_healthy_preds': [(r['pred'], round(r['conf'], 3)) for r in ood_rows if r['class'] == 'Healthy'],
       'rows': ood_rows}
(ROOT / 'results/selected_ood.json').write_text(json.dumps(ood, indent=2))

# 4. occlusion maps: 6x6 grid with a gray (128) square, as in the app
def occlusion(x, label_idx, grid=6):
    base = probs(x)[label_idx]
    cell = 224 // grid
    heat = np.zeros((grid, grid))
    for i in range(grid):
        for j in range(grid):
            o = x.copy()
            o[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] = 128 / 255
            heat[i, j] = max(base - probs(o)[label_idx], 0)
    return heat  # absolute probability drop (shared 0-1 scale, not normalized)


print(json.dumps({k: v for k, v in calib.items()}, indent=1, default=float))
print(json.dumps({k: v for k, v in ood.items() if k != 'rows'}, indent=1, default=float))


def occlusion_figure(out_path):
    """Healthy soybean from PlantVillage, the two PDDB ones in test, and one PDDB disease."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outside = set((ROOT / 'results/test_outside_pddb.txt').read_text().split())
    test = ROOT / 'data/processed/test'
    healthy = sorted((test / 'soybean__healthy').iterdir())
    pv = next(f for f in healthy if f'soybean__healthy/{f.name}' in outside)
    pddb = [f for f in healthy if f'soybean__healthy/{f.name}' not in outside][:2]
    rust = sorted((test / 'soybean__rust').iterdir())[0]
    cases = [(pv, 'Soja sadia\n(formato PlantVillage)'), (pddb[0], 'Soja sadia\n(PDDB)'),
             (pddb[1], 'Soja sadia\n(PDDB)'), (rust, 'Ferrugem da soja\n(PDDB)')]
    fig, ax = plt.subplots(2, 4, figsize=(11, 6.2))
    fig.subplots_adjust(left=0.02, right=0.88, top=0.92, bottom=0.03, wspace=0.08, hspace=0.32)
    rows = []
    for j, (f, title) in enumerate(cases):
        x = np.asarray(Image.open(f).convert('RGB'), dtype=np.float32) / 255.0
        p = probs(x); k = int(p.argmax())
        heat = occlusion(x, k)
        ax[0, j].imshow(x); ax[0, j].set_title(title, fontsize=9)
        ax[1, j].imshow(x); ax[1, j].imshow(np.kron(heat, np.ones((224 // 6, 224 // 6))), cmap='jet', alpha=0.45,
                                            extent=(0, 224, 224, 0), vmin=0, vmax=1)
        ax[1, j].set_title(f'{names[k]}\nconfiança {p[k]:.2f}'.replace('.', ','), fontsize=8.5)
        rows.append({'file': f.name, 'pred': names[k], 'conf': float(p[k])})
        for a in ax[:, j]:
            a.axis('off')
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(0, 1))
    cax = fig.add_axes([0.90, 0.06, 0.015, 0.38])
    fig.colorbar(sm, cax=cax).set_label('Queda da probabilidade\nda classe prevista', fontsize=8.5)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    return rows


if __name__ == '__main__':
    print(occlusion_figure(ROOT.parent / 'TCC/imagens/figura-21-oclusao-soja-sadia.png'))

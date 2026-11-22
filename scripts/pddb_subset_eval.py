"""Per-variant metrics (predictions saved in results/preds), splitting PDDB test
images from those outside it (results/test_outside_pddb.txt)."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from tf_keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parents[1]
g = ImageDataGenerator().flow_from_directory(ROOT / 'data/processed/test', shuffle=False, batch_size=1)
names = list(g.class_indices)
y = np.array(g.classes)
outside = set((ROOT / 'results/test_outside_pddb.txt').read_text().split())
out = np.array([f.replace('\\', '/') in outside for f in g.filenames])
cls_outside_only = {i for i, c in enumerate(names) if out[y == i].all()}
pddb_only_cls = np.array([c not in cls_outside_only for c in y])
res = {'n_test': int(len(y)), 'n_pddb': int((~out).sum()), 'n_outside': int(out.sum()),
       'classes_without_pddb_images': [names[i] for i in sorted(cls_outside_only)], 'variants': {}}
nlb = names.index('corn__northern_leaf_blight')
for p in sorted((ROOT / 'results/preds').glob('*.npy')):
    yp = np.load(p)
    m = ~out
    labels_pddb = sorted(set(y[m]))
    row = {'acc_all': float((yp == y).mean()),
           'acc_pddb': float((yp[m] == y[m]).mean()),
           'f1_macro_pddb': float(f1_score(y[m], yp[m], labels=labels_pddb, average='macro')),
           'acc_outside': float((yp[out] == y[out]).mean()),
           # PDDB images predicted as one of the 3 classes with no PDDB images
           'pddb_pred_into_outside_only_classes': int(np.isin(yp[m], list(cls_outside_only)).sum()),
           'nlb_acc_pddb': float((yp[m & (y == nlb)] == nlb).mean()),
           'nlb_n_pddb': int((m & (y == nlb)).sum()),
           'nlb_acc_outside': float((yp[out & (y == nlb)] == nlb).mean())}
    res['variants'][p.stem] = row
(ROOT / 'results/pddb_subset_metrics.json').write_text(json.dumps(res, indent=2))
print({k: v for k, v in res.items() if k != 'variants'})
for k, r in res['variants'].items():
    print(f"{k:28s} all={r['acc_all']:.4f} pddb={r['acc_pddb']:.4f} f1p={r['f1_macro_pddb']:.4f} outside={r['acc_outside']:.4f} "
          f"pddb->outside_only={r['pddb_pred_into_outside_only_classes']} nlb_pddb={r['nlb_acc_pddb']:.3f}(n={r['nlb_n_pddb']}) nlb_outside={r['nlb_acc_outside']:.3f}")

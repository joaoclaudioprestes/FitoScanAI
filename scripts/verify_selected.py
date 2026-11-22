"""Check the selected variant's numbers (0.35 student without distillation, fp32):
effect of the 0.45 confidence threshold on val and test, and desktop latency (1 and 4 threads)."""
import json, time
from pathlib import Path
import numpy as np
import tensorflow as tf
from tf_keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/distilled/mobilenetv2_student_a035_no_kd_fp32.tflite'
THRESHOLD = 0.45  # Agroveo's MIN_CONFIDENCE

def probs(split):
    it = tf.lite.Interpreter(model_path=str(MODEL), num_threads=8); it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    g = ImageDataGenerator(rescale=1/255).flow_from_directory(
        ROOT / 'data/processed' / split, target_size=(224, 224), batch_size=32,
        class_mode='categorical', shuffle=False)
    P, Y = [], []
    for _ in range(len(g)):
        xb, yb = next(g)
        for x, y in zip(xb, yb):
            it.set_tensor(inp['index'], x[None].astype(np.float32)); it.invoke()
            P.append(it.get_tensor(out['index'])[0]); Y.append(int(np.argmax(y)))
    return np.array(P), np.array(Y)

def threshold_stats(P, Y):
    conf, pred = P.max(1), P.argmax(1)
    keep, err = conf >= THRESHOLD, pred != Y
    return {'n': len(Y), 'retained_pct': 100 * keep.mean(), 'acc_retained_pct': 100 * (~err[keep]).mean(),
            'n_discarded': int((~keep).sum()), 'acc_discarded_pct': 100 * (~err[~keep]).mean() if (~keep).any() else None,
            'errors': int(err.sum()), 'errors_filtered': int((err & ~keep).sum())}

def latency(threads, n=100, warmup=10):
    it = tf.lite.Interpreter(model_path=str(MODEL), num_threads=threads); it.allocate_tensors()
    inp = it.get_input_details()[0]; x = np.random.rand(*inp['shape']).astype(np.float32)
    for _ in range(warmup): it.set_tensor(inp['index'], x); it.invoke()
    t = []
    for _ in range(n):
        s = time.perf_counter(); it.set_tensor(inp['index'], x); it.invoke(); t.append((time.perf_counter() - s) * 1000)
    return {'mean_ms': float(np.mean(t)), 'median_ms': float(np.median(t)), 'p95_ms': float(np.percentile(t, 95))}

res = {s: threshold_stats(*probs(s)) for s in ('val', 'test')}
res['latency_1_thread'], res['latency_4_threads'] = latency(1), latency(4)
(ROOT / 'results/selected_variant_check.json').write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))

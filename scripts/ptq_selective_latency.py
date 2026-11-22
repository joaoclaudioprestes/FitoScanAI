"""Desktop latency (1 thread, Section 3.9.3 protocol), in one session, of the fp32
baseline, full int8 PTQ and int8 PTQ with the two highest-error ops kept in float.
Three protocol repetitions per model."""
import csv, json, math, time
from pathlib import Path
import numpy as np
import tensorflow as tf
import tf_keras as keras
from tf_keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parents[1]
model = keras.models.load_model(ROOT / 'models/base/mobilenetv2_baseline.keras')
train = ImageDataGenerator(rescale=1/255).flow_from_directory(
    ROOT / 'data/processed/train', target_size=(224, 224), batch_size=32,
    class_mode='categorical', shuffle=True, seed=42)

def rep():  # 50 batches, as in notebook 09
    for i, (x, _) in enumerate(train):
        if i >= 50: break
        for img in x: yield [img[None].astype('float32')]

rows = list(csv.DictReader(open(ROOT / 'results/ptq_layer_stats.csv')))
for r in rows:
    sc = float(r['scale']); r['rs'] = math.sqrt(float(r['mean_squared_error'])) / sc if sc else 0
ranked = [r['tensor_name'] for r in sorted(rows, key=lambda r: -r['rs'])]

def latency(blob, n=100, warmup=10):
    it = tf.lite.Interpreter(model_content=blob, num_threads=1); it.allocate_tensors()
    inp = it.get_input_details()[0]; x = np.random.rand(*inp['shape']).astype(np.float32)
    for _ in range(warmup): it.set_tensor(inp['index'], x); it.invoke()
    t = []
    for _ in range(n):
        s = time.perf_counter(); it.set_tensor(inp['index'], x); it.invoke(); t.append((time.perf_counter() - s) * 1000)
    return {'mean_ms': float(np.mean(t)), 'p95_ms': float(np.percentile(t, 95))}

blobs = {'baseline_fp32': (ROOT / 'models/base/mobilenetv2_baseline_fp32.tflite').read_bytes()}
for k in (0, 2):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
    opts = tf.lite.experimental.QuantizationDebugOptions(denylisted_nodes=ranked[:k]) if k else None
    blobs[f'int8_float_layers_{k}'] = tf.lite.experimental.QuantizationDebugger(
        converter=conv, debug_dataset=rep, debug_options=opts).get_nondebug_quantized_model()
res = {name: [latency(b)['mean_ms'] for _ in range(3)] for name, b in blobs.items()}
for name, v in res.items(): print(name, [round(x, 3) for x in v], flush=True)
(ROOT / 'results/ptq_selective_latency.json').write_text(json.dumps(res, indent=2))

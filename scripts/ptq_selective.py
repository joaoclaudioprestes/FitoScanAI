"""Selective int8 PTQ: highest-error layers kept in float; test accuracy."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
import tf_keras as keras
from tf_keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parents[1]
S = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results'
model = keras.models.load_model(ROOT / 'models/base/mobilenetv2_baseline.keras')

def gen(split, shuffle):
    return ImageDataGenerator(rescale=1/255).flow_from_directory(
        ROOT / 'data/processed' / split, target_size=(224, 224), batch_size=32,
        class_mode='categorical', shuffle=shuffle, seed=42)

train = gen('train', True)
def rep():  # 50 batches, as in notebook 09
    for i, (x, _) in enumerate(train):
        if i >= 50: break
        for img in x: yield [img[None].astype('float32')]

rows = list(csv.DictReader(open(S / 'ptq_layer_stats.csv')))
for r in rows:
    sc = float(r['scale']); r['rs'] = math.sqrt(float(r['mean_squared_error'])) / sc if sc else 0
ranked = [r['tensor_name'] for r in sorted(rows, key=lambda r: -r['rs'])]

def accuracy(blob):
    it = tf.lite.Interpreter(model_content=blob, num_threads=8); it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    test = gen('test', False); hits = n = 0
    for _ in range(len(test)):
        xb, yb = next(test)
        for x, y in zip(xb, yb):
            it.set_tensor(inp['index'], x[None].astype(np.float32)); it.invoke()
            hits += int(np.argmax(it.get_tensor(out['index'])[0]) == np.argmax(y)); n += 1
    return hits / n

res = {}
for k in (0, 1, 2):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
    opts = tf.lite.experimental.QuantizationDebugOptions(denylisted_nodes=ranked[:k]) if k else None
    dbg = tf.lite.experimental.QuantizationDebugger(converter=conv, debug_dataset=rep, debug_options=opts)
    blob = dbg.get_nondebug_quantized_model()
    res[k] = {'float_layers': [t.split('/')[-2] for t in ranked[:k]], 'accuracy': accuracy(blob), 'size_mb': len(blob) / 1e6}
    print(k, res[k], flush=True)
json.dump(res, open(S / 'ptq_selective.json', 'w'), indent=2)

"""Validation accuracy of the 13 .tflite variants, to pick the prototype variant
without touching the test set. Writes results/val_selection.json."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tf_keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / 'models'
VARIANTS = {
    'baseline_mobilenetv2': M / 'base/mobilenetv2_baseline_fp32.tflite',
    'pruned_0': M / 'pruned/mobilenetv2_pruned_0.tflite',
    'pruned_50': M / 'pruned/mobilenetv2_pruned_50.tflite',
    'pruned_70': M / 'pruned/mobilenetv2_pruned_70.tflite',
    'pruned_80': M / 'pruned/mobilenetv2_pruned_80.tflite',
    'quant_dynamic': M / 'quantized/mobilenetv2_dynamic.tflite',
    'quant_float16': M / 'quantized/mobilenetv2_float16.tflite',
    'quant_int8': M / 'quantized/mobilenetv2_int8.tflite',
    'quant_qat': M / 'quantized/mobilenetv2_qat.tflite',
    'control_ft3_fp32': M / 'quantized/mobilenetv2_control_ft3_fp32.tflite',
    'distilled_a035_fp32': M / 'distilled/mobilenetv2_distilled_a035_fp32.tflite',
    'student_a035_no_kd_fp32': M / 'distilled/mobilenetv2_student_a035_no_kd_fp32.tflite',
    'distilled_a035': M / 'distilled/mobilenetv2_distilled_a035.tflite',
}

gen = ImageDataGenerator(rescale=1/255).flow_from_directory(
    ROOT / 'data/processed/val', target_size=(224, 224), batch_size=32,
    class_mode='categorical', shuffle=False)
X, Y = [], []
for _ in range(len(gen)):
    xb, yb = next(gen); X.append(xb); Y.append(yb.argmax(1))
X, Y = np.concatenate(X), np.concatenate(Y)

res = {}
for name, path in VARIANTS.items():
    it = tf.lite.Interpreter(model_path=str(path), num_threads=8); it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    scale, zp = inp['quantization']
    pred = []
    for x in X:
        xi = (np.clip(np.round(x / scale + zp), 0, 255).astype(np.uint8)
              if inp['dtype'] == np.uint8 else x.astype(np.float32))
        it.set_tensor(inp['index'], xi[None]); it.invoke()
        pred.append(int(np.argmax(it.get_tensor(out['index'])[0])))
    res[name] = 100 * float((np.array(pred) == Y).mean())
    print(name, round(res[name], 2), flush=True)
(ROOT / 'results/val_selection.json').write_text(json.dumps(res, indent=2))

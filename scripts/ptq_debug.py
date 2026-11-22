"""Baseline int8 PTQ diagnostics: per-layer error (QuantizationDebugger)."""
import json, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
import tf_keras as keras
from tf_keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results'
model = keras.models.load_model(ROOT / 'models/base/mobilenetv2_baseline.keras')

def gen(split, shuffle):
    return ImageDataGenerator(rescale=1/255).flow_from_directory(
        ROOT / 'data/processed' / split, target_size=(224, 224), batch_size=32,
        class_mode='categorical', shuffle=shuffle, seed=42)

train = gen('train', True)
def rep():  # same as notebook 09, fewer batches (the debugger is slow)
    for i, (x, _) in enumerate(train):
        if i >= 10: break
        for img in x: yield [img[None].astype('float32')]

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
dbg = tf.lite.experimental.QuantizationDebugger(converter=conv, debug_dataset=rep)
dbg.run()
csv = OUT / 'ptq_layer_stats.csv'
with open(csv, 'w') as f: dbg.layer_statistics_dump(f)
print('ok', csv)

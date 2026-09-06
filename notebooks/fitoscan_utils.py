"""Funcoes compartilhadas pelos notebooks de compressao (07-10).

Uso no Colab:
    import sys; sys.path.insert(0, str(ROOT))   # ROOT = MyDrive/TCC
    from fitoscan_utils import *

Copie este arquivo para a raiz do projeto no Drive (MyDrive/TCC/).
"""
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

IMG_SIZE = (224, 224)
BATCH_SIZE = 32


# --------------------------------------------------------------------------- #
# dados                                                                        #
# --------------------------------------------------------------------------- #
def make_gen(split_dir, shuffle=False):
    return ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        split_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=shuffle,
    )


def representative_dataset(train_dir, n_batches=100):
    """Gera amostras para quantizacao int8."""
    gen = make_gen(train_dir, shuffle=True)

    def _gen():
        for i, (x, _) in enumerate(gen):
            if i >= n_batches:
                break
            for img in x:
                yield [img[np.newaxis, ...].astype("float32")]

    return _gen


# --------------------------------------------------------------------------- #
# qualidade                                                                    #
# --------------------------------------------------------------------------- #
def quality_metrics(model, gen, class_names):
    gen.reset()
    y_prob = model.predict(gen, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = gen.classes
    rep = classification_report(y_true, y_pred, target_names=class_names,
                                output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": rep["macro avg"]["f1-score"],
        "precision_macro": rep["macro avg"]["precision"],
        "recall_macro": rep["macro avg"]["recall"],
        "f1_weighted": rep["weighted avg"]["f1-score"],
    }, y_true, y_pred


def tflite_quality(tflite_path, gen, class_names):
    """Acuracia / F1 macro de um modelo .tflite sobre o gerador (teste)."""
    it = tf.lite.Interpreter(model_path=str(tflite_path))
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    int8 = inp["dtype"] == np.uint8
    scale, zp = inp["quantization"]

    gen.reset()
    y_true, y_pred = [], []
    for _ in range(len(gen)):
        xb, yb = next(gen)
        for x, y in zip(xb, yb):
            xi = (x / scale + zp).astype(np.uint8) if int8 else x.astype(np.float32)
            it.set_tensor(inp["index"], xi[np.newaxis, ...])
            it.invoke()
            y_pred.append(int(np.argmax(it.get_tensor(out["index"])[0])))
            y_true.append(int(np.argmax(y)))

    rep = classification_report(y_true, y_pred, target_names=class_names,
                                output_dict=True, zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": rep["macro avg"]["f1-score"]}


# --------------------------------------------------------------------------- #
# custo                                                                        #
# --------------------------------------------------------------------------- #
def file_size_mb(path):
    return Path(path).stat().st_size / 1e6


def to_tflite(model, path, quantize=None, rep_data=None):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize == "dynamic":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    elif quantize == "float16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    elif quantize == "int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_data
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.uint8
        conv.inference_output_type = tf.uint8
    blob = conv.convert()
    Path(path).write_bytes(blob)
    return len(blob) / 1e6


def get_flops(model):
    try:
        from tensorflow.python.framework.convert_to_constants import (
            convert_variables_to_constants_v2_as_graph)
        spec = tf.TensorSpec([1, *IMG_SIZE, 3], tf.float32)
        cf = tf.function(lambda x: model(x)).get_concrete_function(spec)
        frozen, _ = convert_variables_to_constants_v2_as_graph(cf)
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        prof = tf.compat.v1.profiler.profile(
            graph=frozen.graph, run_meta=tf.compat.v1.RunMetadata(),
            cmd="op", options=opts)
        return int(prof.total_float_ops)
    except Exception as e:  # pragma: no cover
        print("FLOPs indisponivel:", e)
        return None


def latency_ms(model, n=100, warmup=10):
    x = np.random.rand(1, *IMG_SIZE, 3).astype("float32")
    for _ in range(warmup):
        model(x, training=False)
    t = []
    for _ in range(n):
        s = time.perf_counter()
        model(x, training=False)
        t.append((time.perf_counter() - s) * 1000)
    return {"mean_ms": float(np.mean(t)), "p50_ms": float(np.percentile(t, 50)),
            "p95_ms": float(np.percentile(t, 95))}


def tflite_latency_ms(path, n=100, warmup=10):
    it = tf.lite.Interpreter(model_path=str(path))
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    if inp["dtype"] == np.uint8:
        x = (np.random.rand(*inp["shape"]) * 255).astype(np.uint8)
    else:
        x = np.random.rand(*inp["shape"]).astype(inp["dtype"])
    for _ in range(warmup):
        it.set_tensor(inp["index"], x)
        it.invoke()
    t = []
    for _ in range(n):
        s = time.perf_counter()
        it.set_tensor(inp["index"], x)
        it.invoke()
        t.append((time.perf_counter() - s) * 1000)
    return {"mean_ms": float(np.mean(t)), "p95_ms": float(np.percentile(t, 95))}


# --------------------------------------------------------------------------- #
# tabela comparativa (results/compression_comparison.json)                     #
# --------------------------------------------------------------------------- #
def append_comparison(results_dir, row):
    path = Path(results_dir) / "compression_comparison.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    rows = [r for r in rows if r["name"] != row["name"]]
    rows.append(row)
    path.write_text(json.dumps(rows, indent=2))
    return rows


def profile_tflite(name, tflite_path, quality, results_dir, baseline_acc=None):
    """Monta a linha da tabela para um modelo .tflite ja avaliado."""
    row = {
        "name": name,
        "accuracy": quality["accuracy"],
        "f1_macro": quality["f1_macro"],
        "size_tflite_mb": file_size_mb(tflite_path),
        "latency_tflite_ms": tflite_latency_ms(tflite_path)["mean_ms"],
    }
    if baseline_acc is not None:
        row["accuracy_drop"] = baseline_acc - quality["accuracy"]
    return append_comparison(results_dir, row)

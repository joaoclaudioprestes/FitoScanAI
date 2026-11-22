"""Test confusion matrix and cost profile (params, FLOPs) of the selected model:
MobileNetV2 0.35 student without distillation. Uses saved predictions and the
trained .keras, weights untouched. Same style and profiler as notebook 07."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
import tf_keras as keras
from sklearn.metrics import confusion_matrix
from tf_keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parents[1]
g = ImageDataGenerator().flow_from_directory(ROOT / 'data/processed/test', shuffle=False, batch_size=1)
y = np.array(g.classes)
names = sorted(g.class_indices, key=g.class_indices.get)
pred = np.load(ROOT / 'results/preds/student_a035_no_kd_fp32.npy')
assert len(pred) == len(y)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': '#222222',
                     'axes.linewidth': 0.8, 'image.cmap': 'Greys', 'savefig.dpi': 150})
cm = confusion_matrix(y, pred)
cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
plt.figure(figsize=(16, 14))
sns.heatmap(cm_norm, cmap='Greys', vmin=0, vmax=1, xticklabels=names, yticklabels=names,
            square=True, linewidths=0.3, linecolor='#cccccc',
            cbar_kws={'shrink': 0.6, 'label': 'Proporcao da classe real'})
plt.ylabel('Real'); plt.xlabel('Previsto')
plt.xticks(rotation=90, fontsize=6); plt.yticks(fontsize=6)
plt.tight_layout()
plt.savefig(ROOT / 'results/selected_confusion_matrix.png', dpi=150, bbox_inches='tight')

model = keras.models.load_model(ROOT / 'models/distilled/mobilenetv2_student_a035_no_kd.keras', compile=False)
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2_as_graph
cf = tf.function(lambda x: model(x)).get_concrete_function(tf.TensorSpec([1, 224, 224, 3], tf.float32))
frozen, _ = convert_variables_to_constants_v2_as_graph(cf)
prof = tf.compat.v1.profiler.profile(graph=frozen.graph, run_meta=tf.compat.v1.RunMetadata(), cmd='op',
                                     options=tf.compat.v1.profiler.ProfileOptionBuilder.float_operation())
res = {'accuracy': float((pred == y).mean()), 'params_total': int(model.count_params()),
       'flops': int(prof.total_float_ops), 'macs': int(prof.total_float_ops) // 2,
       'off_diagonal_top': sorted(((int(cm[i, j]), names[i], names[j]) for i in range(len(names))
                                   for j in range(len(names)) if i != j), reverse=True)[:8]}
(ROOT / 'results/selected_profile.json').write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
assert abs(res['accuracy'] - 0.9318) < 5e-4, res['accuracy']

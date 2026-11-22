"""Run the selected model on field photos with the Agroveo app's preprocessing.

Usage: python -I scripts/field_photos.py <photo_dir> [output.json]

Mirrors the app: downscale to 1024 px on the long side, color filter (min 0.12
of pixels with hue 25-170 degrees), center square crop, 224x224 bilinear, /255,
temperature calibration (T = 1.44) and a 0.68 threshold. Also reports the
prediction restricted to soybean classes (the crop chosen in the app).
"""
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "student_no_kd": ROOT / "models/distilled/mobilenetv2_student_a035_no_kd_fp32.tflite",
    "baseline": ROOT / "models/base/mobilenetv2_baseline_fp32.tflite",
}
LABELS = [
    "corn__common_rust", "corn__gray_leaf_spot", "corn__healthy", "corn__northern_leaf_blight",
    "corn__phaeosphaeria_leaf_spot", "corn__physoderma_brown_spot", "corn__southern_leaf_blight",
    "corn__southern_rust", "corn__tropical_rust", "soybean__bacterial_blight", "soybean__brown_spot",
    "soybean__copper_phytotoxicity", "soybean__healthy", "soybean__mosaic_virus",
    "soybean__powldery_mildew", "soybean__rust", "sugarcane__red_stripe", "sugarcane__ring_spot",
    "sugarcane__rust",
]
T, MIN_CONF, MIN_PLANT = 1.44, 0.68, 0.12


def plant_fraction(img):
    # same 40x40 sampling as the app
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
    h, w = hsv.shape[:2]
    sub = hsv[:: max(h // 40, 1), :: max(w // 40, 1)]
    hue, sat, val = sub[..., 0] * 360 / 255, sub[..., 1] / 255, sub[..., 2] / 255
    return float(((sat > 0.15) & (val > 0.08) & (hue >= 25) & (hue <= 170)).mean())


def preprocess(img):
    s = min(img.size)
    left, top = (img.width - s) // 2, (img.height - s) // 2
    img = img.crop((left, top, left + s, top + s)).resize((224, 224), Image.BILINEAR)
    return (np.asarray(img, dtype=np.float32) / 255.0)[None]


def calibrate(p):
    q = np.power(np.clip(p, 0, None), 1 / T)
    return q / q.sum()


def main(folder, out):
    interps = {}
    for name, path in MODELS.items():
        it = tf.lite.Interpreter(model_path=str(path), num_threads=1)
        it.allocate_tensors()
        interps[name] = it
    soy = [i for i, l in enumerate(LABELS) if l.startswith("soybean__")]
    rows = []
    for f in sorted(Path(folder).glob("*.jp*g")):
        img = Image.open(f).convert("RGB")
        img.thumbnail((1024, 1024))
        row = {"file": f.name, "plant_color_fraction": round(plant_fraction(img), 3)}
        row["rejected_by_filter"] = row["plant_color_fraction"] < MIN_PLANT
        x = preprocess(img)
        for name, it in interps.items():
            it.set_tensor(it.get_input_details()[0]["index"], x)
            it.invoke()
            p = calibrate(it.get_tensor(it.get_output_details()[0]["index"])[0])
            top = np.argsort(p)[::-1][:3]
            ps = p[soy] / p[soy].sum()
            k = soy[int(np.argmax(ps))]
            row[name] = {
                "top3": [[LABELS[i], round(float(p[i]), 4)] for i in top],
                "inconclusive": bool(p[top[0]] < MIN_CONF),
                "soybean_only": [LABELS[k], round(float(ps.max()), 4)],
                "soybean_only_inconclusive": bool(ps.max() < MIN_CONF),
            }
        rows.append(row)
    Path(out).write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    for r in rows:
        a = r["student_no_kd"]
        print(r["file"][-22:], r["plant_color_fraction"], a["top3"][0], a["soybean_only"],
              "| base:", r["baseline"]["top3"][0])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ROOT / "results/field_photos.json")

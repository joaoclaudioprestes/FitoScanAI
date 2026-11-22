"""Benchmark every Table 11 variant on the device (TFLite Benchmark Tool, same
protocol as device_benchmark.py), at 1 and 4 threads.
Usage: ANDROID_SERIAL=<ip:port> .venv/bin/python scripts/device_benchmark_all.py"""
import json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import device_benchmark as db
db.RESULT_TIMEOUT_S = 200  # slow variants exceed 60 s per invocation at 1 thread

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    'baseline_mobilenetv2': 'models/base/mobilenetv2_baseline_fp32.tflite',
    'pruned_0': 'models/pruned/mobilenetv2_pruned_0.tflite',
    'pruned_50': 'models/pruned/mobilenetv2_pruned_50.tflite',
    'pruned_70': 'models/pruned/mobilenetv2_pruned_70.tflite',
    'pruned_80': 'models/pruned/mobilenetv2_pruned_80.tflite',
    'quant_dynamic': 'models/quantized/mobilenetv2_dynamic.tflite',
    'quant_float16': 'models/quantized/mobilenetv2_float16.tflite',
    'quant_int8': 'models/quantized/mobilenetv2_int8.tflite',
    'quant_qat': 'models/quantized/mobilenetv2_qat.tflite',
    'control_ft3_fp32': 'models/quantized/mobilenetv2_control_ft3_fp32.tflite',
    'distilled_a035_fp32': 'models/distilled/mobilenetv2_distilled_a035_fp32.tflite',
    'student_a035_no_kd_fp32': 'models/distilled/mobilenetv2_student_a035_no_kd_fp32.tflite',
    'distilled_a035': 'models/distilled/mobilenetv2_distilled_a035.tflite',
}
OUT = ROOT / 'results/device_benchmark_all.json'
COOLDOWN_S = 60

def battery():
    out = db.run_adb(['shell', 'dumpsys', 'battery']).stdout
    get = lambda k: next(l.split(':')[1].strip() for l in out.splitlines() if l.strip().startswith(k))
    return {'level': int(get('level')), 'usb_powered': get('USB powered'), 'ac_powered': get('AC powered'),
            'temperature_c': int(get('temperature')) / 10}

names = sys.argv[1:] or list(MODELS)
res = json.loads(OUT.read_text()) if OUT.exists() else {}
db.check_device()
res.setdefault('_conditions', {})['airplane_mode_on'] = db.run_adb(['shell', 'settings', 'get', 'global', 'airplane_mode_on']).stdout.strip()
for name in names:
    if name in res:
        print('skip', name); continue
    db.run_adb(['shell', 'input', 'keyevent', 'KEYCODE_WAKEUP'])  # screen on: keeps Wi-Fi from sleeping
    b0 = battery()
    print(f'=== {name} battery={b0}', flush=True)
    db.push_model(ROOT / MODELS[name])
    row = {f'{t}_thread': db.benchmark_thread_config(t, 5, 100, 10) for t in (1, 4)}
    row['battery_start'], row['battery_end'] = b0, battery()
    row['time'] = time.strftime('%Y-%m-%d %H:%M')
    res[name] = row
    OUT.write_text(json.dumps(res, indent=2))
    print(name, json.dumps(row), flush=True)
    time.sleep(COOLDOWN_S)

#!/usr/bin/env python3
"""Run TFLite Benchmark Tool on a connected Android device and summarize
latency (1 and 4 threads) and peak memory footprint for TCC Table 4.

Android 10+ blocks executing arbitrary binaries pushed to
/data/local/tmp, so this uses the official APK-based benchmark tool
(org.tensorflow.lite.benchmark) instead of a raw executable: install
once, trigger a run via `am start`, read the result from logcat.

Requires: adb on PATH, a device with USB debugging connected, and the
android_aarch64_benchmark_model.apk (TFLite 2.14.0, matching the
runtime bundled in the Agroveo app).
"""
import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

DEVICE_TMP_DIR = "/data/local/tmp"
BENCHMARK_PACKAGE = "org.tensorflow.lite.benchmark"
BENCHMARK_ACTIVITY = f"{BENCHMARK_PACKAGE}/.BenchmarkModelActivity"
# The final "count=... median=... p95=..." line is more robust than
# "Inference (avg)" alone, which gets skewed by rare outliers (GC
# pauses, thermal throttling) that show up as a single huge sample.
# The tool prints this same line twice: once for a short warm-up trial
# (a handful of runs) and once for the real --num_runs measurement, so
# the trial line must not be mistaken for completion.
STATS_LINE_RE = re.compile(
    r"count=(\d+) first=\d+ curr=\d+ min=([\d.]+) max=([\d.]+) "
    r"avg=([\d.]+) std=[\d.]+ p5=[\d.]+ median=([\d.]+) p95=([\d.]+)"
)
# printed once, only after the real measurement (not the warm-up trial)
# finishes, so it is the reliable "run is done" signal to poll for.
DONE_MARKER_RE = re.compile(r"Inference timings in us:")
PEAK_MEMORY_RE = re.compile(r"Overall peak memory footprint \(MB\).*?:\s*([\d.]+)")
RESULT_TIMEOUT_S = 60
POLL_INTERVAL_S = 1


def run_adb(args, check=True):
    result = subprocess.run(["adb", *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        sys.exit(f"adb {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def check_device():
    result = run_adb(["devices"])
    lines = [line for line in result.stdout.splitlines()[1:] if line.strip()]
    if not lines:
        sys.exit("No Android device found. Connect device, enable USB debugging, retry.")
    print(f"Device detected: {lines[0]}")


def install_benchmark_apk(apk_path: Path):
    run_adb(["install", "-r", "-d", "-g", str(apk_path)])


def push_model(model_path: Path):
    run_adb(["push", str(model_path), f"{DEVICE_TMP_DIR}/model.tflite"])


def run_single_benchmark(num_threads: int, num_runs: int, warmup_runs: int) -> str:
    run_adb(["logcat", "-c"])
    benchmark_args = (
        f"--graph={DEVICE_TMP_DIR}/model.tflite "
        f"--num_threads={num_threads} "
        f"--num_runs={num_runs} "
        f"--warmup_runs={warmup_runs} "
        "--use_xnnpack=true "
        "--report_peak_memory_footprint=true"
    )
    run_adb([
        "shell", "am", "start", "-S",
        "-n", BENCHMARK_ACTIVITY,
        "--es", "args", f'"{benchmark_args}"',
    ])

    output = ""
    deadline = time.monotonic() + RESULT_TIMEOUT_S
    while time.monotonic() < deadline:
        time.sleep(POLL_INTERVAL_S)
        output = run_adb(["logcat", "-d", "-s", "tflite"]).stdout
        if DONE_MARKER_RE.search(output):
            # the peak-memory line is printed a beat after this marker,
            # so wait once more before treating the log as final.
            time.sleep(2 * POLL_INTERVAL_S)
            output = run_adb(["logcat", "-d", "-s", "tflite"]).stdout
            break
    return output


def parse_output(output: str):
    # the stats line is printed twice (a short trial run, then the real
    # one with the requested --num_runs); the last match is the real one.
    stats_matches = STATS_LINE_RE.findall(output)
    if not stats_matches:
        return None
    _count, _min_us, _max_us, avg_us, median_us, p95_us = stats_matches[-1]
    memory_match = PEAK_MEMORY_RE.search(output)
    peak_memory_mb = float(memory_match.group(1)) if memory_match else None
    return float(avg_us), float(median_us), float(p95_us), peak_memory_mb


def summarize(mean_samples_ms, median_samples_ms, p95_samples_ms, peak_memory_samples_mb):
    summary = {
        "mean_ms": round(statistics.median(mean_samples_ms), 2),
        "median_ms": round(statistics.median(median_samples_ms), 2),
        "p95_ms": round(statistics.median(p95_samples_ms), 2),
    }
    if peak_memory_samples_mb:
        summary["peak_memory_mb"] = round(max(peak_memory_samples_mb), 2)
    return summary


def benchmark_thread_config(num_threads: int, iterations: int, num_runs: int, warmup_runs: int):
    # ponytail: each invocation already reports its own avg/median/p95
    # over num_runs internal samples; running several invocations and
    # taking the median-of-medians smooths out one-off device noise
    # (GC pause, thermal throttling) without needing raw per-run timing.
    mean_samples_ms, median_samples_ms, p95_samples_ms = [], [], []
    peak_memory_samples_mb = []
    for i in range(iterations):
        output = run_single_benchmark(num_threads, num_runs, warmup_runs)
        parsed = parse_output(output)
        if parsed is None:
            print(f"  iteration {i + 1}: no result in logcat, skipping", file=sys.stderr)
            continue
        avg_us, median_us, p95_us, peak_memory_mb = parsed
        mean_samples_ms.append(avg_us / 1000)
        median_samples_ms.append(median_us / 1000)
        p95_samples_ms.append(p95_us / 1000)
        if peak_memory_mb is not None:
            peak_memory_samples_mb.append(peak_memory_mb)
        print(f"  iteration {i + 1}/{iterations}: median={median_us / 1000:.3f} ms, p95={p95_us / 1000:.3f} ms")
    if not median_samples_ms:
        sys.exit(f"No valid samples collected for num_threads={num_threads}.")
    return summarize(mean_samples_ms, median_samples_ms, p95_samples_ms, peak_memory_samples_mb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-apk", required=True, type=Path,
        help="Path to android_aarch64_benchmark_model.apk (TFLite 2.14.0)",
    )
    parser.add_argument(
        "--model", type=Path,
        default=Path("models/distilled/mobilenetv2_student_a035_no_kd_fp32.tflite"),
        help="Path to local .tflite model (default: selected variant for the prototype)",
    )
    parser.add_argument(
        "--iterations", type=int, default=5,
        help="Number of benchmark invocations per thread config, to smooth device noise",
    )
    parser.add_argument(
        "--num-runs", type=int, default=100,
        help="--num_runs per invocation (matches the desktop protocol: mean of 100 runs)",
    )
    parser.add_argument("--warmup-runs", type=int, default=10, help="--warmup_runs per invocation")
    parser.add_argument(
        "--output", type=Path, default=Path("results/device_benchmark.json"),
        help="Where to save the summarized results",
    )
    parser.add_argument(
        "--skip-install", action="store_true",
        help="Skip APK install (use if already installed on the device)",
    )
    args = parser.parse_args()

    if not args.benchmark_apk.exists():
        sys.exit(f"Benchmark APK not found: {args.benchmark_apk}")
    if not args.model.exists():
        sys.exit(f"Model file not found: {args.model}")

    check_device()
    if not args.skip_install:
        print("Installing benchmark APK...")
        install_benchmark_apk(args.benchmark_apk)
    print("Pushing model to device...")
    push_model(args.model)

    results = {}
    for num_threads in (1, 4):
        print(f"\nRunning benchmark with num_threads={num_threads} ({args.iterations} iterations)...")
        results[f"{num_threads}_thread"] = benchmark_thread_config(
            num_threads, args.iterations, args.num_runs, args.warmup_runs
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {args.output}")

    print("\nSummary for TCC Table 4 (mean; median; p95 ms | peak memory MB):")
    for label, stats in results.items():
        print(
            f"  {label}: {stats['mean_ms']}; {stats['median_ms']}; {stats['p95_ms']} ms"
            f" | {stats.get('peak_memory_mb', '-')} MB"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run a sustained inference session on a connected Android device to
check thermal throttling, per Section 3.10.2: compare the median
latency of the first 100 inferences against the last 100 of a longer
run, for the variant selected for the prototype.

The official APK-based TFLite Benchmark Tool only reports aggregate
stats per invocation (median/p95 over the whole run), not per-run raw
timings, so this launches the benchmark activity repeatedly back to
back with no cooldown between launches (num_blocks x runs_per_block
total inferences) and treats each launch's own median as one block.
Consecutive launches with no rest accumulate device heat the same way
a single continuous session would.

Requires: adb on PATH, a device with USB debugging connected, and the
android_aarch64_benchmark_model.apk installed (see device_benchmark.py).
"""
import argparse
import json
import sys
from pathlib import Path

from device_benchmark import (
    check_device,
    install_benchmark_apk,
    parse_output,
    push_model,
    run_single_benchmark,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-apk", required=True, type=Path)
    parser.add_argument(
        "--model", type=Path,
        default=Path("models/distilled/mobilenetv2_student_a035_no_kd_fp32.tflite"),
    )
    parser.add_argument(
        "--num-threads", type=int, default=4,
        help="Thread count to use, matching the app's usage configuration",
    )
    parser.add_argument("--blocks", type=int, default=10, help="Number of back-to-back launches")
    parser.add_argument("--runs-per-block", type=int, default=100, help="--num_runs per launch")
    parser.add_argument("--warmup-runs", type=int, default=2, help="--warmup_runs per launch")
    parser.add_argument("--output", type=Path, default=Path("results/thermal_session.json"))
    parser.add_argument("--skip-install", action="store_true")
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

    blocks = []
    total_runs = args.blocks * args.runs_per_block
    print(f"\nRunning {args.blocks} blocks of {args.runs_per_block} runs "
          f"({total_runs} total inferences, num_threads={args.num_threads}), back to back...")
    for i in range(args.blocks):
        output = run_single_benchmark(args.num_threads, args.runs_per_block, args.warmup_runs)
        parsed = parse_output(output)
        if parsed is None:
            sys.exit(f"Block {i + 1}: no result in logcat, aborting.")
        avg_us, median_us, p95_us, peak_memory_mb = parsed
        blocks.append({
            "block": i + 1,
            "median_ms": round(median_us / 1000, 3),
            "p95_ms": round(p95_us / 1000, 3),
            "peak_memory_mb": peak_memory_mb,
        })
        print(f"  block {i + 1}/{args.blocks}: median={median_us / 1000:.3f} ms, p95={p95_us / 1000:.3f} ms")

    first_median_ms = blocks[0]["median_ms"]
    last_median_ms = blocks[-1]["median_ms"]
    degradation_pct = round((last_median_ms - first_median_ms) / first_median_ms * 100, 1)

    result = {
        "num_threads": args.num_threads,
        "blocks": blocks,
        "first_block_median_ms": first_median_ms,
        "last_block_median_ms": last_median_ms,
        "degradation_pct": degradation_pct,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(f"\nSaved results to {args.output}")
    print(f"\nFirst block median: {first_median_ms} ms")
    print(f"Last block median:  {last_median_ms} ms")
    print(f"Change: {degradation_pct}%")


if __name__ == "__main__":
    main()

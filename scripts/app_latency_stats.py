#!/usr/bin/env python3
"""Summarize median/p95 in-app inference latency from values read off the
Agroveo result screen ("Analisado em X ms"), per the protocol in
Section 3.8.2 (10+ inferences, device idle, no concurrent app).
"""

import argparse
import statistics
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "latencies_ms",
        nargs="+",
        type=float,
        help="Inference times in ms as shown in the app, e.g. 6 6 5 7 6 8 6 5 6 7",
    )
    args = parser.parse_args()

    values = sorted(args.latencies_ms)
    if len(values) < 10:
        print(
            "Warning: fewer than 10 samples, Section 3.8.2 expects 10+.",
            file=sys.stderr,
        )

    p95_index = int(0.95 * (len(values) - 1))
    print(f"n = {len(values)}")
    print(f"mean_ms = {round(statistics.mean(values), 2)}")
    print(f"median_ms = {round(statistics.median(values), 2)}")
    print(f"p95_ms = {round(values[p95_index], 2)}")


if __name__ == "__main__":
    main()

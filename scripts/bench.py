#!/usr/bin/env python3
"""Run the K-means benchmark sweep and collect one CSV of results.

Every configuration runs the CPU reference (unless N exceeds --verify-max-n),
the baseline and the optimized GPU versions on the same generated input.

Example:
    python scripts/bench.py
    python scripts/bench.py --sizes 10000,100000,1000000 --ks 8,32 --repeat 10
"""
import argparse
import csv
import itertools
import os
import subprocess
import sys

EXIT_VERIFY_FAIL = 3


def default_binary():
    name = "kmeans.exe" if os.name == "nt" else "kmeans"
    return os.path.join(".", name)


def int_list(text):
    return [int(x) for x in text.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default=default_binary(), help="path to the kmeans binary")
    ap.add_argument("--sizes", default="10000,100000,1000000,4000000",
                    help="comma-separated N values")
    ap.add_argument("--ds", default="16", help="comma-separated D values")
    ap.add_argument("--ks", default="16", help="comma-separated K values")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--impl", default="all", help="cpu | baseline | opt | all")
    ap.add_argument("--verify-max-n", type=int, default=4000000,
                    help="skip the (slow) CPU reference above this N")
    ap.add_argument("--out", default=os.path.join("results", "bench.csv"))
    args = ap.parse_args()

    if not os.path.exists(args.bin):
        sys.exit(f"binary not found: {args.bin} (build first, or pass --bin)")
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    header, rows, problems = None, [], []
    configs = itertools.product(int_list(args.ds), int_list(args.ks), int_list(args.sizes))
    for d, k, n in configs:
        cmd = [args.bin, "--impl", args.impl, "--n", str(n), "--d", str(d), "--k", str(k),
               "--iters", str(args.iters), "--repeat", str(args.repeat),
               "--warmup", str(args.warmup), "--seed", str(args.seed),
               "--csv", "--csv-header"]
        if n > args.verify_max_n:
            cmd.append("--no-verify")
        print("$ " + " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        sys.stderr.write(proc.stderr)

        if proc.returncode not in (0, EXIT_VERIFY_FAIL):
            problems.append(f"N={n} D={d} K={k}: exit code {proc.returncode}")
            continue
        if proc.returncode == EXIT_VERIFY_FAIL:
            problems.append(f"N={n} D={d} K={k}: verification FAILED")

        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        if not lines:
            problems.append(f"N={n} D={d} K={k}: no CSV output")
            continue
        reader = csv.reader(lines)
        this_header = next(reader)
        header = header or this_header
        rows.extend(reader)

    if header is None:
        sys.exit("no results collected")
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {args.out}")

    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  " + p)
        sys.exit(1)


if __name__ == "__main__":
    main()

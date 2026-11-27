#!/usr/bin/env python3
"""Collect profiler evidence for the baseline and optimized kernels.

ncu  (Nsight Compute): one launch of each main kernel (assign_*, update_*)
     per implementation, saved as .ncu-rep plus a text "details" page.
     Compare in the GUI with `ncu-ui`: open the baseline report, use
     "Add Baseline", then open the optimized report.
nsys (Nsight Systems): a timeline of each implementation, plus summary
     tables showing how much time goes to kernels vs. memory copies.

Profiler timings are NOT benchmark results: ncu replays each kernel several
times with locked clocks. Use scripts/bench.py for timings and these reports
to explain them.

Example:
    python scripts/profile.py
    python scripts/profile.py --tool ncu --n 1000000 --k 32
"""
import argparse
import os
import shutil
import subprocess
import sys


def default_binary():
    name = "kmeans.exe" if os.name == "nt" else "kmeans"
    return os.path.join(".", name)


def run(cmd, log_path=None):
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = proc.stdout + proc.stderr
    if log_path:
        with open(log_path, "w") as f:
            f.write(output)
    if proc.returncode != 0:
        print(output[-2000:])
        if "ERR_NVGPUCTRPERM" in output:
            print("\nNo permission to read GPU performance counters. See the README "
                  "section 'Profiling permissions'.")
        sys.exit(f"command failed with exit code {proc.returncode}")
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default=default_binary())
    ap.add_argument("--tool", choices=["ncu", "nsys", "both"], default="both")
    ap.add_argument("--n", type=int, default=1000000)
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--set", default="full", help="ncu section set (basic, detailed, full)")
    ap.add_argument("--outdir", default="profiles")
    args = ap.parse_args()

    if not os.path.exists(args.bin):
        sys.exit(f"binary not found: {args.bin} (build first, or pass --bin)")
    os.makedirs(args.outdir, exist_ok=True)
    tag = f"N{args.n}_D{args.d}_K{args.k}"

    def app(impl):
        return [args.bin, "--impl", impl, "--n", str(args.n), "--d", str(args.d),
                "--k", str(args.k), "--iters", str(args.iters), "--repeat", "1",
                "--warmup", "0", "--no-verify"]

    if args.tool in ("ncu", "both"):
        if not shutil.which("ncu"):
            sys.exit("ncu not found on PATH (it ships with the CUDA Toolkit)")
        for impl in ("baseline", "opt"):
            for step in ("assign", "update"):
                kernel = f"{step}_{impl}"
                base = os.path.join(args.outdir, f"ncu_{kernel}_{tag}")
                # Skip the first 2 launches so caches and clocks are warm.
                run(["ncu", "-k", f"regex:^{kernel}", "--launch-skip", "2",
                     "--launch-count", "1", "--set", args.set, "-f", "-o", base] + app(impl))
                run(["ncu", "--import", base + ".ncu-rep", "--page", "details"],
                    log_path=base + "_details.txt")

    if args.tool in ("nsys", "both"):
        if not shutil.which("nsys"):
            sys.exit("nsys not found on PATH (it ships with the CUDA Toolkit)")
        for impl in ("baseline", "opt"):
            base = os.path.join(args.outdir, f"nsys_{impl}_{tag}")
            run(["nsys", "profile", "--stats=true", "--force-overwrite=true", "-o", base]
                + app(impl), log_path=base + "_stats.txt")

    print(f"\nprofiles written to {args.outdir}/")


if __name__ == "__main__":
    main()

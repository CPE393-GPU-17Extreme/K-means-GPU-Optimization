#!/usr/bin/env python3
"""Plot a K/D sweep produced by scripts/bench.py (one N, several K and D).

Writes, next to the CSV:
  fig_kd_steps.png    assignment and update time vs K, baseline vs optimized,
                      one line per D (log-log)
  fig_kd_speedup.png  kernel speedup of optimized over baseline vs K, per D
  kd_summary.md       speedup tables (kernels, assign, update)

Example:
    python scripts/bench.py --sizes 1000000 --ks 4,16,64,256 --ds 2,16,64 --out results/bench_kd.csv
    python scripts/plot_kd.py --csv results/bench_kd.csv
"""
import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MARKERS = ["o", "s", "^", "D", "v", "P"]


def load(path):
    data = defaultdict(dict)  # (impl, D) -> K -> row
    ns = set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for key in ("N", "D", "K", "iters", "assign_ms", "update_ms", "loop_ms", "total_ms"):
                r[key] = float(r[key])
            data[(r["impl"], int(r["D"]))][int(r["K"])] = r
            ns.add(int(r["N"]))
    return data, ns


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=os.path.join("results", "bench_kd.csv"))
    args = ap.parse_args()

    data, ns = load(args.csv)
    out_dir = os.path.dirname(args.csv) or "."
    ds = sorted({d for (impl, d) in data if impl in ("baseline", "opt")})
    if len(ns) != 1:
        print(f"warning: CSV contains several N values {sorted(ns)}; plotting all rows together")
    n_label = ", ".join(f"{n:,}" for n in sorted(ns))
    iters = int(next(iter(next(iter(data.values())).values()))["iters"])

    # Figure 1: assignment and update time vs K.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=False)
    for ax, step, title in ((axes[0], "assign_ms", "Assignment step"),
                            (axes[1], "update_ms", "Update step")):
        for j, d in enumerate(ds):
            marker = MARKERS[j % len(MARKERS)]
            for impl, style, color in (("baseline", "-", "tab:blue"), ("opt", "--", "tab:orange")):
                rows = data.get((impl, d), {})
                ks = sorted(rows)
                if not ks:
                    continue
                ax.plot(ks, [rows[k][step] for k in ks], linestyle=style, marker=marker,
                        color=color, label=f"{impl}, D={d}")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Number of clusters K")
        ax.set_ylabel(f"Time for {iters} iterations (ms)")
        ax.set_title(title, fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", fontsize=8)
    fig.suptitle(f"K-means step times, N={n_label}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    p1 = os.path.join(out_dir, "fig_kd_steps.png")
    fig.savefig(p1, dpi=200)
    plt.close(fig)

    # Figure 2: kernel speedup vs K.
    fig, ax = plt.subplots(figsize=(6, 3.8))
    tables = {"kernels": "loop_ms", "assign": "assign_ms", "update": "update_ms"}
    speed = {name: defaultdict(dict) for name in tables}  # name -> D -> K -> x
    for j, d in enumerate(ds):
        base, opt = data.get(("baseline", d), {}), data.get(("opt", d), {})
        ks = sorted(set(base) & set(opt))
        for name, key in tables.items():
            for k in ks:
                speed[name][d][k] = base[k][key] / opt[k][key]
        ax.plot(ks, [speed["kernels"][d][k] for k in ks], marker=MARKERS[j % len(MARKERS)],
                label=f"D={d}")
    ax.axhline(1.0, color="black", linewidth=0.8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Kernel speedup, optimized vs baseline (x)")
    ax.set_title(f"N={n_label}, {iters} iterations", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p2 = os.path.join(out_dir, "fig_kd_speedup.png")
    fig.savefig(p2, dpi=200)
    plt.close(fig)

    # Summary tables.
    all_ks = sorted({k for name in speed for d in speed[name] for k in speed[name][d]})
    md = ["# K/D sweep summary", "", f"Source: `{args.csv}`, N={n_label}, {iters} iterations.",
          "Speedup = baseline time / optimized time.", ""]
    for name in tables:
        md += [f"## {name}", "", "| D \\ K | " + " | ".join(str(k) for k in all_ks) + " |",
               "|---:|" + "---:|" * len(all_ks)]
        for d in ds:
            cells = [f"{speed[name][d][k]:.2f}x" if k in speed[name][d] else "-" for k in all_ks]
            md.append(f"| {d} | " + " | ".join(cells) + " |")
        md.append("")
    p3 = os.path.join(out_dir, "kd_summary.md")
    with open(p3, "w") as f:
        f.write("\n".join(md))
    print("wrote:\n  " + "\n  ".join((p1, p2, p3)))


if __name__ == "__main__":
    main()

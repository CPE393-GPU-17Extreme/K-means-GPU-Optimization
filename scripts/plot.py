#!/usr/bin/env python3
"""Plot benchmark results produced by scripts/bench.py.

For each (D, K) pair in the CSV this writes, next to the CSV:
  fig_runtime_D{D}_K{K}.png    runtime vs N (log-log), with std-dev error bars
  fig_speedup_D{D}_K{K}.png    speedup vs N (opt vs baseline, GPU vs CPU)
  fig_breakdown_D{D}_K{K}.png  time per phase (H2D, prep, assign, update, D2H)
and a summary.md table that can be pasted into the README or report.

Requires matplotlib.

Example:
    python scripts/plot.py
    python scripts/plot.py --csv results/bench.csv
"""
import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NUMERIC = ["N", "D", "K", "iters", "repeat", "h2d_ms", "prep_ms", "assign_ms", "update_ms",
           "d2h_ms", "loop_ms", "loop_std_ms", "total_ms", "total_std_ms", "total_min_ms"]
PHASES = [("h2d_ms", "H2D copy"), ("prep_ms", "transpose"), ("assign_ms", "assign"),
          ("update_ms", "update"), ("d2h_ms", "D2H copy")]
STYLE = {"cpu": ("tab:gray", "o"), "baseline": ("tab:blue", "s"), "opt": ("tab:orange", "^")}


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for key in NUMERIC:
                r[key] = float(r[key])
            rows.append(r)
    return rows


def by_impl(rows):
    out = defaultdict(dict)  # impl -> N -> row
    for r in rows:
        out[r["impl"]][int(r["N"])] = r
    return out


def plot_runtime(data, title, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for impl in ("cpu", "baseline", "opt"):
        if impl not in data:
            continue
        color, marker = STYLE[impl]
        ns = sorted(data[impl])
        tot = [data[impl][n]["total_ms"] for n in ns]
        tot_sd = [data[impl][n]["total_std_ms"] for n in ns]
        label = "CPU reference" if impl == "cpu" else f"{impl} (incl. transfers)"
        ax.errorbar(ns, tot, yerr=tot_sd, color=color, marker=marker, capsize=3, label=label)
        if impl != "cpu":
            loop = [data[impl][n]["loop_ms"] for n in ns]
            loop_sd = [data[impl][n]["loop_std_ms"] for n in ns]
            ax.errorbar(ns, loop, yerr=loop_sd, color=color, marker=marker, linestyle="--",
                        capsize=3, mfc="none", label=f"{impl} (kernels only)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of points N")
    ax.set_ylabel("Time (ms)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def speedups(data):
    """Returns {N: {name: value}} for every N where the inputs exist."""
    out = {}
    base, opt, cpu = data.get("baseline", {}), data.get("opt", {}), data.get("cpu", {})
    for n in sorted(set(base) | set(opt)):
        s = {}
        if n in base and n in opt:
            s["opt vs baseline (kernels)"] = base[n]["loop_ms"] / opt[n]["loop_ms"]
            s["opt vs baseline (end to end)"] = base[n]["total_ms"] / opt[n]["total_ms"]
        if n in cpu and n in opt:
            s["opt vs CPU (end to end)"] = cpu[n]["total_ms"] / opt[n]["total_ms"]
        if n in cpu and n in base:
            s["baseline vs CPU (end to end)"] = cpu[n]["total_ms"] / base[n]["total_ms"]
        if s:
            out[n] = s
    return out


def plot_speedup(sp, title, path):
    names = sorted({k for s in sp.values() for k in s})
    if not names:
        return False
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in names:
        ns = [n for n in sorted(sp) if name in sp[n]]
        ax.plot(ns, [sp[n][name] for n in ns], marker="o", label=name)
    ax.axhline(1.0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of points N")
    ax.set_ylabel("Speedup (x)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def plot_breakdown(data, title, path):
    """One panel per N (each with its own y-axis), stacked phases per impl."""
    impls = [i for i in ("baseline", "opt") if i in data]
    if not impls:
        return False
    ns = sorted(set.intersection(*(set(data[i]) for i in impls)))
    if not ns:
        return False
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(1, len(ns), figsize=(2.2 * len(ns) + 1.5, 3.8), squeeze=False)
    for ax, n in zip(axes[0], ns):
        bottom = [0.0] * len(impls)
        for p, (key, label) in enumerate(PHASES):
            vals = [data[impl][n][key] for impl in impls]
            ax.bar(range(len(impls)), vals, 0.6, bottom=bottom, color=colors[p],
                   edgecolor="black", linewidth=0.4, label=label)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_xticks(range(len(impls)))
        ax.set_xticklabels(impls, fontsize=8)
        ax.set_title(f"N = {n:,}", fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
    axes[0][0].set_ylabel("Time (ms)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", fontsize=8)
    fig.suptitle(title + " - time per phase", fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.84, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=os.path.join("results", "bench.csv"))
    args = ap.parse_args()

    rows = load(args.csv)
    out_dir = os.path.dirname(args.csv) or "."
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r["D"]), int(r["K"]))].append(r)

    md = ["# Benchmark summary", "",
          f"Source: `{args.csv}`. Times are means over the repeated runs; "
          "'kernels' excludes host-device transfers, 'end to end' includes them.", ""]
    written = []
    for (d, k), grp in sorted(groups.items()):
        data = by_impl(grp)
        iters = int(grp[0]["iters"])
        tag = f"D{d}_K{k}"
        title = f"K-means, D={d}, K={k}, {iters} iterations"

        p = os.path.join(out_dir, f"fig_runtime_{tag}.png")
        plot_runtime(data, title, p)
        written.append(p)
        sp = speedups(data)
        p = os.path.join(out_dir, f"fig_speedup_{tag}.png")
        if plot_speedup(sp, title, p):
            written.append(p)
        p = os.path.join(out_dir, f"fig_breakdown_{tag}.png")
        if plot_breakdown(data, title, p):
            written.append(p)

        md += [f"## D={d}, K={k}, iters={iters}", "",
               "| N | impl | total (ms) | sd | kernels (ms) | assign | update | H2D | D2H | verify |",
               "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in sorted(grp, key=lambda r: (r["N"], r["impl"])):
            md.append(f"| {int(r['N']):,} | {r['impl']} | {r['total_ms']:.3f} | "
                      f"{r['total_std_ms']:.3f} | {r['loop_ms']:.3f} | {r['assign_ms']:.3f} | "
                      f"{r['update_ms']:.3f} | {r['h2d_ms']:.3f} | {r['d2h_ms']:.3f} | "
                      f"{r['verify']} |")
        if sp:
            names = sorted({key for s in sp.values() for key in s})
            md += ["", "| N | " + " | ".join(names) + " |",
                   "|---:|" + "---:|" * len(names)]
            for n in sorted(sp):
                cells = [f"{sp[n][x]:.2f}x" if x in sp[n] else "-" for x in names]
                md.append(f"| {n:,} | " + " | ".join(cells) + " |")
        md.append("")

    summary = os.path.join(out_dir, "summary.md")
    with open(summary, "w") as f:
        f.write("\n".join(md))
    written.append(summary)
    print("wrote:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()

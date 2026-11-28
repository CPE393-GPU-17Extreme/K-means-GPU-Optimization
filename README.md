# CUDA K-means Clustering

CPE 393 GPU Programming final project.

**Goal.** Accelerate Lloyd's K-means clustering on an NVIDIA GPU, starting from a
straightforward CUDA port (baseline) and improving it with targeted
optimizations, with every GPU result checked against a trusted CPU reference.

## Team

| Member | Student ID | Contributions |
|---|---|---|
| _Name_ | _ID_ | _e.g. CPU reference, verification, README_ |
| _Name_ | _ID_ | _e.g. baseline and optimized kernels_ |
| _Name_ | _ID_ | _e.g. benchmarking, profiling, plots_ |

Final version: commit `________` / tag `v1.0`.

## Requirements

- NVIDIA GPU, compute capability 6.0 or newer
- CUDA Toolkit 11.5+ (for `-arch=native`; older toolkits work with an explicit `ARCH`)
- Linux: GNU Make and a C++17 host compiler. Windows: Visual Studio 2019/2022 with the
  C++ workload (`cl.exe` on `PATH`, e.g. from the "x64 Native Tools" prompt)
- Python 3.8+ with `matplotlib` for the benchmark and plot scripts (`pip install matplotlib`)
- Nsight Compute (`ncu`) and Nsight Systems (`nsys`) for profiling; both ship with the CUDA Toolkit

Tested on: _GPU model, driver version, CUDA version, OS (fill in from the first lines
the program prints)._

## Build

Linux:

```bash
make                  # builds ./kmeans for the GPU in this machine
make ARCH=sm_75       # or target a specific architecture (T4 = sm_75, RTX 30xx = sm_86, RTX 40xx = sm_89)
```

Windows (PowerShell, from the repository root):

```powershell
nvcc -O3 -lineinfo -std=c++17 -arch=native -Iinclude src/main.cu src/kmeans_cpu.cpp src/verify.cpp src/kmeans_baseline.cu src/kmeans_opt.cu -o kmeans.exe
```

## Run

```bash
./kmeans                                   # baseline + optimized, verified against the CPU, N=100k D=16 K=16
./kmeans --n 1000000 --d 32 --k 32 --iters 20 --repeat 10
./kmeans --impl opt --no-verify --n 10000000
./kmeans --input data/points.csv --k 8     # your own data: one point per line, comma-separated
./kmeans --help
```

Example output (fields explained below):

```
K-means: N=100000 D=16 K=16 iters=20 seed=42
[cpu]      total   ...  ms | inertia ...
GPU 0: <name> | CC x.y | ... SMs | ... GB | smem/block opt-in ... KB
[baseline] step check: labels exact ..., near-tie ..., wrong 0 (worst gap ...) | centroid vs mean ... -> OK
[baseline] total ... ms (sd ..., min ...) | loop ... ms (sd ...) | h2d ... prep ... assign ... update ... d2h ...
[baseline] full run: centroid vs mean ... | inertia diff vs CPU ... | info: centroid err vs CPU ..., label mismatch ...%
[baseline] verify PASS | inertia ...
[opt     ] ...
```

## Input data

By default the program generates `K` Gaussian blobs (centers uniform in
[-10, 10]^D, standard deviation `--sigma`) from `--seed`. The generator is a
self-contained SplitMix64, so the same seed gives the same data on every OS and
compiler. Initial centroids are `K` distinct input points picked with the same
RNG (Forgy initialization), and every implementation starts from the same
centroids.

Any numeric CSV (one point per row, a header row is skipped) can be used with
`--input`.

## Algorithm and implementations

All versions run exactly `--iters` iterations of Lloyd's algorithm (no early
stopping), so they perform identical work:

1. **Assign:** label each point with its nearest centroid (squared Euclidean
   distance; ties go to the lowest index).
2. **Update:** move each centroid to the mean of its points. An empty cluster
   keeps its previous centroid.

| File | Description |
|---|---|
| `src/kmeans_cpu.cpp` | Trusted reference. Single-threaded, double-precision distances and sums. |
| `src/kmeans_baseline.cu` | One thread per point. Row-major points, centroids read from global memory, one global `atomicAdd` per point per dimension. |
| `src/kmeans_opt.cu` | Same work mapping plus three optimizations (below). |
| `src/main.cu` | Data generation, CLI, timing statistics, runs the checks. |
| `src/verify.cpp` | Correctness checks (double precision), described below. |
| `include/cuda_utils.h` | `CUDA_CHECK` and the CUDA-event phase timer. |

### Optimizations in `kmeans_opt.cu`

1. **SoA layout for coalesced loads.** Points are transposed once on the GPU to
   dimension-major order (`points_t[d*N + i]`), so a warp reads 32 consecutive
   floats instead of 32 addresses `D` floats apart.
2. **Centroids in shared memory.** Each block loads the `K x D` centroid table once.
   All threads of a warp read the same centroid value at the same time, which is a
   conflict-free broadcast.
3. **Per-block reduction before global atomics.** Each block accumulates partial
   sums and counts in shared memory, then flushes them with one global atomic per
   entry. This reduces global atomics per iteration from `N*(D+1)` to about
   `blocks*K*(D+1)`, and the update kernel launches only enough blocks to fill the
   GPU (grid-stride loop). The shared row stride is padded to an odd number to
   avoid bank conflicts between different labels.

**Limit:** the optimized kernels need about `4*K*(D+1)` bytes of shared memory per
block. The program checks this and skips `opt` with a message when it does not fit.

## Verifying results

With verification on (the default), the CPU reference runs on the same input
and initial centroids, and each GPU implementation must pass these checks
(details and rationale in `include/verify.h`):

1. **Step check**, one iteration from the shared initial centroids, all N points:
   - Every GPU label is the nearest centroid, or a *near-tie*: the distance gap to
     the nearest centroid, divided by the magnitude scale of the float computation
     `S = sum_d (|x_d| + |c_d|)^2`, is at most `--tie-tol` (default `1e-5`). Float
     rounding is about `1e-7 * S`, so any larger gap is a real error. The number of
     wrong labels must be 0.
   - Every GPU centroid equals the double-precision mean of the points the GPU
     assigned to it, within relative error `--update-tol` (default `1e-4`).
2. **Full run**, after all iterations and for every timed repeat:
   - The GPU centroids equal the mean of the GPU's own final labels (`--update-tol`).
   - The final inertia (sum of squared distances, the K-means objective) matches the
     CPU reference within relative difference `--inertia-tol` (default `1e-3`).

The centroid error and label mismatch against the CPU run are printed for
information but are not pass criteria. K-means is sensitive to rounding: a point
almost equidistant from two centroids (relative gap around `1e-7`, which appears
from about N = 70,000 with the default data) can be labelled differently in float
and double. That one flip moves two centroids slightly, later iterations follow a
slightly different path, and the final centroids can differ by about `1e-3`
although both implementations are correct. The step check isolates single
iterations, so it detects real errors without being affected by this. The program
exits with code 3 if any check fails.

## Timing method

- GPU times use CUDA events on the default stream, recorded at each phase boundary
  and read once at the end, so timing adds no synchronization between kernels.
- `total` covers H2D copies, preprocessing, all iterations, and D2H copies.
  `loop` (= assign + update) excludes data transfers. Device memory allocation is
  not timed.
- Each GPU configuration runs `--warmup` untimed runs, then `--repeat` timed runs.
  Reported values are the mean, sample standard deviation and minimum.
- The CPU reference is timed once with `std::chrono::steady_clock`.

## Reproducing the benchmarks

```bash
python scripts/bench.py                  # writes results/bench.csv
python scripts/plot.py                   # writes results/fig_*.png and results/summary.md
```

Defaults: N = 10^4, 10^5, 10^6, 4x10^6; D = 16; K = 16; 20 iterations; 1 warmup;
5 repeats. All sizes up to 4x10^6 are verified against the CPU. Change the sweep
with `--sizes`, `--ds`, `--ks`, `--repeat`, for example:

```bash
python scripts/bench.py --sizes 100000,1000000 --ks 4,16,64 --out results/bench_k.csv
python scripts/plot.py --csv results/bench_k.csv
```

## Profiling

```bash
python scripts/profile.py                # ncu + nsys, N=10^6 D=16 K=16
python scripts/profile.py --tool ncu --n 4000000 --k 32
```

Outputs go to `profiles/`:

- `ncu_<kernel>_*.ncu-rep`: Nsight Compute report for one launch of `assign_baseline`,
  `update_baseline`, `assign_opt` and `update_opt`. The `_details.txt` files hold a
  text copy. To compare, open the baseline report in `ncu-ui`, choose
  *Add Baseline*, then open the optimized report.
- `nsys_<impl>_*.nsys-rep` and `_stats.txt`: timeline and the split between kernel
  time and memory copies.

Profiler timings are not benchmark results, because `ncu` replays kernels with
locked clocks. Timings come from `bench.py`, and the profiles explain them.

### Profiling permissions

If `ncu` reports `ERR_NVGPUCTRPERM`:

- **Windows:** in NVIDIA Control Panel, enable *Desktop > Enable Developer Settings*,
  then set *Developer > Manage GPU Performance Counters* to *Allow access to all users*.
- **Linux:** run `ncu` with `sudo`, or have an administrator set
  `options nvidia NVreg_RestrictProfilingToAdminUsers=0`.

## Repository layout

```
include/   kmeans.h (API), cuda_utils.h (error checks, timers), verify.h (checks)
src/       main.cu, kmeans_cpu.cpp, verify.cpp, kmeans_baseline.cu, kmeans_opt.cu
scripts/   bench.py, plot.py, profile.py
results/   benchmark CSVs, figures, summary.md
profiles/  Nsight Compute / Nsight Systems reports
data/      optional input CSVs
```

## Credits

- No external code or datasets. Synthetic data is generated by the program.
- SplitMix64 generator: S. Vigna, public-domain reference implementation.
- Plots use matplotlib.

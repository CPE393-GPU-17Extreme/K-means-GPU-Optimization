// kmeans.h - shared declarations for the CPU reference and the CUDA implementations.
//
// Data layout at the API boundary:
//   points    : N x D, row-major (point i, dimension d at points[i * D + d])
//   centroids : K x D, row-major
//   labels    : N cluster indices in [0, K)
//
// Every implementation runs the same algorithm (Lloyd's K-means) for a fixed
// number of iterations, so all versions do identical work and can be timed
// fairly:
//   repeat `iters` times:
//     1. assignment: label each point with its nearest centroid
//        (squared L2 distance, ties go to the lowest centroid index)
//     2. update: move each centroid to the mean of its points; a centroid
//        with no points keeps its previous position
// Returned labels come from the last assignment step and returned centroids
// from the last update step.
#pragma once

#include <string>

struct GpuTimes {
    float h2d_ms = 0.f;     // host -> device copies (points + initial centroids)
    float prep_ms = 0.f;    // one-time on-device preprocessing (layout transpose)
    float assign_ms = 0.f;  // assignment step, summed over iterations
    float update_ms = 0.f;  // update step incl. memsets, summed over iterations
    float d2h_ms = 0.f;     // device -> host copies (centroids + labels)
    float total_ms = 0.f;   // start of first H2D copy to end of last D2H copy
};

// Trusted CPU reference: single-threaded, double-precision distances and sums.
void kmeans_cpu(const float* points, int N, int D, int K, int iters,
                const float* init_centroids, float* out_centroids, int* out_labels);

// Baseline CUDA version: one thread per point, row-major (AoS) points,
// centroids read from global memory, one global atomicAdd per point per
// dimension in the update step.
void kmeans_gpu_baseline(const float* h_points, int N, int D, int K, int iters,
                         const float* h_init, float* h_centroids, int* h_labels,
                         GpuTimes* times);

// Optimized CUDA version: dimension-major (SoA) points for coalesced loads,
// centroids cached in shared memory, per-block shared-memory accumulation
// before a small number of global atomics.
void kmeans_gpu_opt(const float* h_points, int N, int D, int K, int iters,
                    const float* h_init, float* h_centroids, int* h_labels,
                    GpuTimes* times);

// True if the optimized kernels fit this K and D in shared memory on the
// current device. On false, `why` (if non-null) explains the limit.
bool kmeans_opt_supported(int K, int D, std::string* why);

// kmeans_baseline.cu - straightforward CUDA port of the reference algorithm.
//
// Work mapping: one thread per point in both steps.
//
// Known inefficiencies (addressed in kmeans_opt.cu):
//   * Points are row-major (AoS). Thread i reads points[i*D + d], so the 32
//     threads of a warp touch addresses D floats apart: uncoalesced loads.
//   * Every thread re-reads all K*D centroid values from global memory.
//   * The update step issues one global atomicAdd per point per dimension
//     (N*D float atomics + N int atomics per iteration). With small K many
//     threads hit the same few addresses, so the atomics serialize.
#include "../includes/cuda_utils.h"
#include "../includes/kmeans.h"

#include <cfloat>

// Kernels have external linkage so profilers show plain names (no
// "(anonymous namespace)::" prefix); names are unique across files.
constexpr int kBlock = 256;

__global__ void assign_baseline(const float* points, const float* centroids,
                                int* labels, int N, int D, int K) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const float* p = points + static_cast<size_t>(i) * D;
    float best = FLT_MAX;
    int best_k = 0;
    for (int k = 0; k < K; ++k) {
        const float* c = centroids + static_cast<size_t>(k) * D;
        float dist = 0.f;
        for (int d = 0; d < D; ++d) {
            const float diff = p[d] - c[d];
            dist += diff * diff;
        }
        if (dist < best) {  // strict: ties keep the lowest index
            best = dist;
            best_k = k;
        }
    }
    labels[i] = best_k;
}

__global__ void update_baseline(const float* points, const int* labels,
                                float* sums, int* counts, int N, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const int l = labels[i];
    atomicAdd(&counts[l], 1);
    const float* p = points + static_cast<size_t>(i) * D;
    float* s = sums + static_cast<size_t>(l) * D;
    for (int d = 0; d < D; ++d) atomicAdd(&s[d], p[d]);
}

// One thread per centroid coordinate. Empty clusters keep their old position.
__global__ void finalize_baseline(const float* sums, const int* counts,
                                  float* centroids, int K, int D) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K * D) return;
    const int count = counts[j / D];
    if (count > 0) centroids[j] = sums[j] / static_cast<float>(count);
}

void kmeans_gpu_baseline(const float* h_points, int N, int D, int K, int iters,
                         const float* h_init, float* h_centroids, int* h_labels,
                         GpuTimes* times) {
    const size_t points_bytes = static_cast<size_t>(N) * D * sizeof(float);
    const size_t cent_bytes = static_cast<size_t>(K) * D * sizeof(float);

    float* d_points = nullptr;
    float* d_centroids = nullptr;
    float* d_sums = nullptr;
    int* d_counts = nullptr;
    int* d_labels = nullptr;
    CUDA_CHECK(cudaMalloc(&d_points, points_bytes));
    CUDA_CHECK(cudaMalloc(&d_centroids, cent_bytes));
    CUDA_CHECK(cudaMalloc(&d_sums, cent_bytes));
    CUDA_CHECK(cudaMalloc(&d_counts, K * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_labels, N * sizeof(int)));

    const int grid_points = ceil_div(N, kBlock);
    const int grid_cents = ceil_div(static_cast<long long>(K) * D, kBlock);

    PhaseTimer timer(iters);
    timer.start();
    CUDA_CHECK(cudaMemcpy(d_points, h_points, points_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroids, h_init, cent_bytes, cudaMemcpyHostToDevice));
    timer.after_h2d();
    timer.after_prep();  // no preprocessing in the baseline

    for (int it = 0; it < iters; ++it) {
        assign_baseline<<<grid_points, kBlock>>>(d_points, d_centroids, d_labels, N, D, K);
        CUDA_CHECK_LAUNCH();
        timer.after_assign(it);

        CUDA_CHECK(cudaMemsetAsync(d_sums, 0, cent_bytes));
        CUDA_CHECK(cudaMemsetAsync(d_counts, 0, K * sizeof(int)));
        update_baseline<<<grid_points, kBlock>>>(d_points, d_labels, d_sums, d_counts, N, D);
        CUDA_CHECK_LAUNCH();
        finalize_baseline<<<grid_cents, kBlock>>>(d_sums, d_counts, d_centroids, K, D);
        CUDA_CHECK_LAUNCH();
        timer.after_update(it);
    }

    CUDA_CHECK(cudaMemcpy(h_centroids, d_centroids, cent_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_labels, d_labels, N * sizeof(int), cudaMemcpyDeviceToHost));
    timer.after_d2h();
    *times = timer.collect();

    CUDA_CHECK(cudaFree(d_points));
    CUDA_CHECK(cudaFree(d_centroids));
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_labels));
}

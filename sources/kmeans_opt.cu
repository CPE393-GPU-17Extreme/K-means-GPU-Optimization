#include "cuda_utils.h"
#include "kmeans.h"

#include <cfloat>
#include <cstddef>

namespace {

constexpr int kBlock = 256;

__global__ void transpose_points(const float* points, float* points_soa, int N, int D) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * D;
    if (index >= total) return;

    const size_t point = index / D;
    const size_t dim = index % D;
    points_soa[dim * N + point] = points[index];
}

__global__ void assign_opt(const float* points_soa, const float* centroids,
                           int* labels, int N, int D, int K) {
    extern __shared__ float shared_centroids[];

    const int centroid_values = K * D;
    for (int i = threadIdx.x; i < centroid_values; i += blockDim.x) {
        shared_centroids[i] = centroids[i];
    }
    __syncthreads();

    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= N) return;

    float best_distance = FLT_MAX;
    int best_cluster = 0;

    for (int cluster = 0; cluster < K; ++cluster) {
        float distance = 0.0f;
        for (int dim = 0; dim < D; ++dim) {
            const float value = points_soa[static_cast<size_t>(dim) * N + point];
            const float center = shared_centroids[cluster * D + dim];
            const float diff = value - center;
            distance += diff * diff;
        }
        if (distance < best_distance) {
            best_distance = distance;
            best_cluster = cluster;
        }
    }

    labels[point] = best_cluster;
}

__global__ void update_opt(const float* points, const int* labels,
                           float* sums, int* counts, int N, int D) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= N) return;

    const int cluster = labels[point];
    atomicAdd(&counts[cluster], 1);

    for (int dim = 0; dim < D; ++dim) {
        const float value = points[static_cast<size_t>(point) * D + dim];
        atomicAdd(&sums[static_cast<size_t>(cluster) * D + dim], value);
    }
}

__global__ void finalize_opt(const float* sums, const int* counts,
                             float* centroids, int K, int D) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= K * D) return;

    const int count = counts[index / D];
    if (count > 0) {
        centroids[index] = sums[index] / static_cast<float>(count);
    }
}

}

bool kmeans_opt_supported(int K, int D, std::string* why) {
    if (K < 1 || D < 1) {
        if (why) *why = "K and D must be positive";
        return false;
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    const size_t required_bytes = static_cast<size_t>(K) * D * sizeof(float);
    if (required_bytes > properties.sharedMemPerBlock) {
        if (why) *why = "Centroids need more shared memory than one block provides";
        return false;
    }

    if (why) why->clear();
    return true;
}

void kmeans_gpu_opt(const float* h_points, int N, int D, int K, int iters,
                    const float* h_init, float* h_centroids, int* h_labels,
                    GpuTimes* times) {
    const size_t points_bytes = static_cast<size_t>(N) * D * sizeof(float);
    const size_t centroids_bytes = static_cast<size_t>(K) * D * sizeof(float);
    const size_t counts_bytes = static_cast<size_t>(K) * sizeof(int);
    const size_t shared_centroids_bytes = centroids_bytes;

    float* d_points = nullptr;
    float* d_points_soa = nullptr;
    float* d_centroids = nullptr;
    float* d_sums = nullptr;
    int* d_counts = nullptr;
    int* d_labels = nullptr;

    CUDA_CHECK(cudaMalloc(&d_points, points_bytes));
    CUDA_CHECK(cudaMalloc(&d_points_soa, points_bytes));
    CUDA_CHECK(cudaMalloc(&d_centroids, centroids_bytes));
    CUDA_CHECK(cudaMalloc(&d_sums, centroids_bytes));
    CUDA_CHECK(cudaMalloc(&d_counts, counts_bytes));
    CUDA_CHECK(cudaMalloc(&d_labels, static_cast<size_t>(N) * sizeof(int)));

    const int grid_points = ceil_div(N, kBlock);
    const int grid_values = ceil_div(static_cast<long long>(K) * D, kBlock);
    const int grid_transpose = ceil_div(static_cast<long long>(N) * D, kBlock);

    PhaseTimer timer(iters);
    timer.start();
    CUDA_CHECK(cudaMemcpy(d_points, h_points, points_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroids, h_init, centroids_bytes, cudaMemcpyHostToDevice));
    timer.after_h2d();

    transpose_points<<<grid_transpose, kBlock>>>(d_points, d_points_soa, N, D);
    CUDA_CHECK_LAUNCH();
    timer.after_prep();

    for (int it = 0; it < iters; ++it) {
        assign_opt<<<grid_points, kBlock, shared_centroids_bytes>>>(
            d_points_soa, d_centroids, d_labels, N, D, K);
        CUDA_CHECK_LAUNCH();
        timer.after_assign(it);

        CUDA_CHECK(cudaMemsetAsync(d_sums, 0, centroids_bytes));
        CUDA_CHECK(cudaMemsetAsync(d_counts, 0, counts_bytes));
        update_opt<<<grid_points, kBlock>>>(d_points, d_labels, d_sums, d_counts, N, D);
        CUDA_CHECK_LAUNCH();
        finalize_opt<<<grid_values, kBlock>>>(d_sums, d_counts, d_centroids, K, D);
        CUDA_CHECK_LAUNCH();
        timer.after_update(it);
    }

    CUDA_CHECK(cudaMemcpy(h_centroids, d_centroids, centroids_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_labels, d_labels, static_cast<size_t>(N) * sizeof(int),
                          cudaMemcpyDeviceToHost));
    timer.after_d2h();
    *times = timer.collect();

    CUDA_CHECK(cudaFree(d_points));
    CUDA_CHECK(cudaFree(d_points_soa));
    CUDA_CHECK(cudaFree(d_centroids));
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_labels));
}

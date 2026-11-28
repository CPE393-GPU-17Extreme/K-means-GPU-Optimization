// kmeans_opt.cu - optimized CUDA implementation.
//
// Same algorithm and work mapping as the baseline (one thread per point), with
// three targeted changes:
//
// 1. SoA layout (coalescing). Points are transposed once on the device to
//    dimension-major order: coordinate d of point i is at points_t[d*N + i].
//    Consecutive threads now read consecutive addresses, so each warp load is
//    one or a few 128-byte transactions instead of up to 32.
//
// 2. Centroids in shared memory (assignment step). Each block loads the K*D
//    centroid values once; afterwards every thread reads them from shared
//    memory. All threads of a warp read the same centroid value at the same
//    time, which is a broadcast with no bank conflicts.
//
// 3. Per-block accumulation (update step). Each block accumulates partial
//    sums and counts in shared memory with shared atomics, then adds them to
//    global memory once per block. Global atomics drop from N*(D+1) per
//    iteration to about num_blocks*K*(D+1). The update kernel uses a
//    grid-stride loop with only enough blocks to fill the GPU. The shared
//    row stride is padded to an odd number so threads holding different
//    labels land in different banks.
//
// Limits: both kernels need the centroid table in shared memory, so K*D is
// bounded by the device's shared memory per block (checked by
// kmeans_opt_supported). The point is still re-read from global (L1-cached)
// memory for every centroid; caching it in registers is a possible next step.
#include "cuda_utils.h"
#include "kmeans.h"

#include <algorithm>
#include <cfloat>
#include <string>

// Kernels have external linkage so profilers show plain names (no
// "(anonymous namespace)::" prefix); names are unique across files.
constexpr int kBlock = 256;

// Odd row stride for the shared sum table, to spread labels across banks.
static inline int padded_stride(int D) { return (D % 2 == 0) ? D + 1 : D; }

static size_t assign_smem_bytes(int K, int D) {
    return static_cast<size_t>(K) * D * sizeof(float);
}

static size_t update_smem_bytes(int K, int D) {
    return (static_cast<size_t>(K) * padded_stride(D) + K) * sizeof(float);
}

// One thread per output element; writes are coalesced. Runs once per run.
__global__ void transpose_aos_to_soa(const float* __restrict__ aos,
                                     float* __restrict__ soa, int N, int D) {
    const size_t total = static_cast<size_t>(N) * D;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t d = idx / N;
        const size_t i = idx % N;
        soa[idx] = aos[i * D + d];
    }
}

__global__ void assign_opt(const float* __restrict__ points_t,
                           const float* __restrict__ centroids,
                           int* __restrict__ labels, int N, int D, int K) {
    extern __shared__ float s_cent[];  // K*D floats
    for (int j = threadIdx.x; j < K * D; j += blockDim.x) s_cent[j] = centroids[j];
    __syncthreads();

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;  // after the barrier, so every thread reached it

    float best = FLT_MAX;
    int best_k = 0;
    for (int k = 0; k < K; ++k) {
        const float* c = s_cent + k * D;
        float dist = 0.f;
        for (int d = 0; d < D; ++d) {
            const float diff = points_t[static_cast<size_t>(d) * N + i] - c[d];
            dist += diff * diff;
        }
        if (dist < best) {  // strict: ties keep the lowest index
            best = dist;
            best_k = k;
        }
    }
    labels[i] = best_k;
}

__global__ void update_opt(const float* __restrict__ points_t,
                           const int* __restrict__ labels,
                           float* __restrict__ sums, int* __restrict__ counts,
                           int N, int D, int K, int stride) {
    extern __shared__ float s_mem[];
    float* s_sum = s_mem;                                  // K rows of `stride`
    int* s_cnt = reinterpret_cast<int*>(s_mem + K * stride);  // K counts

    for (int j = threadIdx.x; j < K * stride; j += blockDim.x) s_sum[j] = 0.f;
    for (int j = threadIdx.x; j < K; j += blockDim.x) s_cnt[j] = 0;
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x) {
        const int l = labels[i];
        atomicAdd(&s_cnt[l], 1);
        float* row = s_sum + l * stride;
        for (int d = 0; d < D; ++d) {
            atomicAdd(&row[d], points_t[static_cast<size_t>(d) * N + i]);
        }
    }
    __syncthreads();

    // Flush this block's partial results: one global atomic per entry.
    for (int j = threadIdx.x; j < K * D; j += blockDim.x) {
        const float v = s_sum[(j / D) * stride + (j % D)];
        if (v != 0.f) atomicAdd(&sums[j], v);
    }
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        const int c = s_cnt[j];
        if (c != 0) atomicAdd(&counts[j], c);
    }
}

__global__ void finalize_opt(const float* __restrict__ sums,
                             const int* __restrict__ counts,
                             float* __restrict__ centroids, int K, int D) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K * D) return;
    const int count = counts[j / D];
    if (count > 0) centroids[j] = sums[j] / static_cast<float>(count);
}

// Opts a kernel into more than 48 KB of dynamic shared memory when needed.
template <typename Kernel>
static void set_dynamic_smem(Kernel kernel, size_t bytes) {
    if (bytes > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(bytes)));
    }
}

bool kmeans_opt_supported(int K, int D, std::string* why) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    int optin = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    const size_t need = std::max(assign_smem_bytes(K, D), update_smem_bytes(K, D));
    if (need <= static_cast<size_t>(optin)) return true;
    if (why) {
        *why = "optimized kernels need " + std::to_string(need) +
               " bytes of shared memory per block, device allows " + std::to_string(optin) +
               " (reduce K or D)";
    }
    return false;
}

void kmeans_gpu_opt(const float* h_points, int N, int D, int K, int iters,
                    const float* h_init, float* h_centroids, int* h_labels,
                    GpuTimes* times) {
    const size_t points_bytes = static_cast<size_t>(N) * D * sizeof(float);
    const size_t cent_bytes = static_cast<size_t>(K) * D * sizeof(float);
    const int stride = padded_stride(D);
    const size_t smem_assign = assign_smem_bytes(K, D);
    const size_t smem_update = update_smem_bytes(K, D);
    set_dynamic_smem(assign_opt, smem_assign);
    set_dynamic_smem(update_opt, smem_update);

    float* d_points_aos = nullptr;
    float* d_points_t = nullptr;
    float* d_centroids = nullptr;
    float* d_sums = nullptr;
    int* d_counts = nullptr;
    int* d_labels = nullptr;
    CUDA_CHECK(cudaMalloc(&d_points_aos, points_bytes));
    CUDA_CHECK(cudaMalloc(&d_points_t, points_bytes));
    CUDA_CHECK(cudaMalloc(&d_centroids, cent_bytes));
    CUDA_CHECK(cudaMalloc(&d_sums, cent_bytes));
    CUDA_CHECK(cudaMalloc(&d_counts, K * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_labels, N * sizeof(int)));

    // Launch configuration.
    int dev = 0, num_sms = 0, blocks_per_sm = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, update_opt,
                                                             kBlock, smem_update));
    blocks_per_sm = std::max(blocks_per_sm, 1);
    const int grid_points = ceil_div(N, kBlock);
    const int grid_update = std::max(1, std::min(grid_points, num_sms * blocks_per_sm));
    const int grid_cents = ceil_div(static_cast<long long>(K) * D, kBlock);
    const int grid_transpose = std::min(ceil_div(static_cast<long long>(N) * D, kBlock), 65535);

    PhaseTimer timer(iters);
    timer.start();
    CUDA_CHECK(cudaMemcpy(d_points_aos, h_points, points_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroids, h_init, cent_bytes, cudaMemcpyHostToDevice));
    timer.after_h2d();

    transpose_aos_to_soa<<<grid_transpose, kBlock>>>(d_points_aos, d_points_t, N, D);
    CUDA_CHECK_LAUNCH();
    timer.after_prep();

    for (int it = 0; it < iters; ++it) {
        assign_opt<<<grid_points, kBlock, smem_assign>>>(d_points_t, d_centroids, d_labels,
                                                         N, D, K);
        CUDA_CHECK_LAUNCH();
        timer.after_assign(it);

        CUDA_CHECK(cudaMemsetAsync(d_sums, 0, cent_bytes));
        CUDA_CHECK(cudaMemsetAsync(d_counts, 0, K * sizeof(int)));
        update_opt<<<grid_update, kBlock, smem_update>>>(d_points_t, d_labels, d_sums, d_counts,
                                                         N, D, K, stride);
        CUDA_CHECK_LAUNCH();
        finalize_opt<<<grid_cents, kBlock>>>(d_sums, d_counts, d_centroids, K, D);
        CUDA_CHECK_LAUNCH();
        timer.after_update(it);
    }

    CUDA_CHECK(cudaMemcpy(h_centroids, d_centroids, cent_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_labels, d_labels, N * sizeof(int), cudaMemcpyDeviceToHost));
    timer.after_d2h();
    *times = timer.collect();

    CUDA_CHECK(cudaFree(d_points_aos));
    CUDA_CHECK(cudaFree(d_points_t));
    CUDA_CHECK(cudaFree(d_centroids));
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_labels));
}

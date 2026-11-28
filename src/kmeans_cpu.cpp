// kmeans_cpu.cpp - trusted single-threaded reference (double precision).
//
// Kept deliberately simple so its correctness is easy to inspect. It follows
// the exact algorithm described in kmeans.h; the GPU versions are checked
// against its output.
#include "../includes/kmeans.h"

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <vector>

void kmeans_cpu(const float* points, int N, int D, int K, int iters,
                const float* init_centroids, float* out_centroids, int* out_labels) {
    const size_t KD = static_cast<size_t>(K) * D;
    std::vector<double> centroids(init_centroids, init_centroids + KD);
    std::vector<double> sums(KD);
    std::vector<long long> counts(K);

    for (int it = 0; it < iters; ++it) {
        // Assignment step.
        for (int i = 0; i < N; ++i) {
            const float* p = points + static_cast<size_t>(i) * D;
            double best = DBL_MAX;
            int best_k = 0;
            for (int k = 0; k < K; ++k) {
                const double* c = centroids.data() + static_cast<size_t>(k) * D;
                double dist = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double diff = static_cast<double>(p[d]) - c[d];
                    dist += diff * diff;
                }
                if (dist < best) {  // strict: ties keep the lowest index
                    best = dist;
                    best_k = k;
                }
            }
            out_labels[i] = best_k;
        }

        // Update step.
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0LL);
        for (int i = 0; i < N; ++i) {
            const int l = out_labels[i];
            const float* p = points + static_cast<size_t>(i) * D;
            double* s = sums.data() + static_cast<size_t>(l) * D;
            for (int d = 0; d < D; ++d) s[d] += p[d];
            ++counts[l];
        }
        for (int k = 0; k < K; ++k) {
            if (counts[k] == 0) continue;  // empty cluster keeps its centroid
            const double inv = 1.0 / static_cast<double>(counts[k]);
            for (int d = 0; d < D; ++d) {
                const size_t j = static_cast<size_t>(k) * D + d;
                centroids[j] = sums[j] * inv;
            }
        }
    }

    for (size_t j = 0; j < KD; ++j) out_centroids[j] = static_cast<float>(centroids[j]);
}

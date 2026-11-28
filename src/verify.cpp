// verify.cpp - correctness checks for K-means results. See verify.h.
#include "verify.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

AssignCheck check_assignment(const float* points, const float* centroids, const int* labels,
                             int N, int D, int K, double tie_tol) {
    AssignCheck r;
    std::vector<double> dist(K);
    for (int i = 0; i < N; ++i) {
        const float* p = points + static_cast<size_t>(i) * D;
        int best = 0;
        for (int k = 0; k < K; ++k) {
            const float* c = centroids + static_cast<size_t>(k) * D;
            double d2 = 0.0;
            for (int d = 0; d < D; ++d) {
                const double diff = static_cast<double>(p[d]) - c[d];
                d2 += diff * diff;
            }
            dist[k] = d2;
            if (d2 < dist[best]) best = k;
        }

        const int l = labels[i];
        if (l < 0 || l >= K) {
            ++r.wrong;
            continue;
        }
        if (l == best) {
            ++r.exact;
            continue;
        }

        const float* cl = centroids + static_cast<size_t>(l) * D;
        const float* cb = centroids + static_cast<size_t>(best) * D;
        double scale = 0.0;
        for (int d = 0; d < D; ++d) {
            const double m = std::fabs(static_cast<double>(p[d])) +
                             std::max(std::fabs(static_cast<double>(cl[d])),
                                      std::fabs(static_cast<double>(cb[d])));
            scale += m * m;
        }
        const double gap = (dist[l] - dist[best]) / std::max(scale, DBL_MIN);
        r.worst_gap = std::max(r.worst_gap, gap);
        if (gap <= tie_tol) {
            ++r.near_tie;
        } else {
            ++r.wrong;
        }
    }
    return r;
}

double check_update(const float* points, const int* labels, const float* centroids,
                    const float* fallback, int N, int D, int K) {
    std::vector<double> sums(static_cast<size_t>(K) * D, 0.0);
    std::vector<long long> counts(K, 0);
    for (int i = 0; i < N; ++i) {
        const int l = labels[i];
        if (l < 0 || l >= K) return HUGE_VAL;
        ++counts[l];
        const float* p = points + static_cast<size_t>(i) * D;
        double* s = sums.data() + static_cast<size_t>(l) * D;
        for (int d = 0; d < D; ++d) s[d] += p[d];
    }

    double worst = 0.0;
    for (int k = 0; k < K; ++k) {
        if (counts[k] == 0 && fallback == nullptr) continue;
        for (int d = 0; d < D; ++d) {
            const size_t j = static_cast<size_t>(k) * D + d;
            const double expected = counts[k] > 0
                                        ? sums[j] / static_cast<double>(counts[k])
                                        : static_cast<double>(fallback[j]);
            const double err = std::fabs(static_cast<double>(centroids[j]) - expected) /
                               std::max(1.0, std::fabs(expected));
            worst = std::max(worst, err);
        }
    }
    return worst;
}

double inertia(const float* points, const float* centroids, const int* labels, int N, int D) {
    double total = 0.0;
    for (int i = 0; i < N; ++i) {
        const float* p = points + static_cast<size_t>(i) * D;
        const float* c = centroids + static_cast<size_t>(labels[i]) * D;
        for (int d = 0; d < D; ++d) {
            const double diff = static_cast<double>(p[d]) - c[d];
            total += diff * diff;
        }
    }
    return total;
}

double max_rel_diff(const float* a, const float* b, size_t n) {
    double worst = 0.0;
    for (size_t j = 0; j < n; ++j) {
        const double ref = b[j];
        const double err = std::fabs(static_cast<double>(a[j]) - ref) / std::max(1.0, std::fabs(ref));
        worst = std::max(worst, err);
    }
    return worst;
}

double label_mismatch(const int* a, const int* b, int N) {
    long long diff = 0;
    for (int i = 0; i < N; ++i) diff += (a[i] != b[i]);
    return N > 0 ? static_cast<double>(diff) / N : 0.0;
}

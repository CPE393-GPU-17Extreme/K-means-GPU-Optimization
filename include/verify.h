// verify.h - correctness checks for K-means results (host code, double precision).
//
// Why not just compare the final GPU result with the CPU result?
// Lloyd's algorithm is sensitive to rounding: a point whose two nearest
// centroids are almost equally far (relative gap ~1e-7) can be labelled
// differently in float (GPU) and double (CPU). One such flip moves two
// centroids slightly, later iterations follow a slightly different path, and
// the final results can differ by much more than rounding error even though
// both implementations are correct.
//
// So the GPU result is checked in a way that does not depend on matching the
// CPU path exactly:
//   1. Step check: one iteration from the shared initial centroids.
//      - Every GPU label must be the nearest centroid, or within a rounding
//        tolerance of it (a near-tie). Any other label is an error.
//      - Every GPU centroid must equal the mean of the points the GPU itself
//        assigned to it.
//   2. Full run: after all iterations,
//      - the GPU centroids must equal the mean of the GPU's own final labels,
//      - the final inertia (the K-means objective) must match the CPU
//        reference within a relative tolerance.
//   The centroid error and label mismatch against the CPU run are reported
//   as information only.
#pragma once

#include <cstddef>

struct AssignCheck {
    long long exact = 0;     // label is the nearest centroid (lowest index on ties)
    long long near_tie = 0;  // another centroid is nearest, but within tie_tol
    long long wrong = 0;     // label is not a nearest centroid: an error
    double worst_gap = 0.0;  // largest scaled distance gap among non-exact labels
};

// Checks labels produced against `centroids`. For a label l that is not the
// nearest centroid b, the gap (d(x,c_l) - d(x,c_b)) is divided by the scale of
// the float computation, S = sum_d (|x_d| + max(|c_l,d|, |c_b,d|))^2, and
// accepted as a near-tie if gap / S <= tie_tol. Float rounding in the squared
// distance is bounded by a few float epsilons (~1e-7) times S, so tie_tol=1e-5
// leaves a wide margin while still catching any real assignment error.
AssignCheck check_assignment(const float* points, const float* centroids, const int* labels,
                             int N, int D, int K, double tie_tol);

// Max relative error |c - mean| / max(1, |mean|) between `centroids` and the
// double-precision mean of the points carrying each label. A cluster with no
// points is compared with `fallback` (its previous centroid) if given, and
// skipped otherwise. Returns a large value if any label is out of range.
double check_update(const float* points, const int* labels, const float* centroids,
                    const float* fallback, int N, int D, int K);

// Sum of squared distances from each point to its labelled centroid.
double inertia(const float* points, const float* centroids, const int* labels, int N, int D);

// Max of |a[j] - b[j]| / max(1, |b[j]|).
double max_rel_diff(const float* a, const float* b, size_t n);

// Fraction of positions where the two label arrays differ.
double label_mismatch(const int* a, const int* b, int N);

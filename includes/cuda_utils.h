// cuda_utils.h - error checking and CUDA-event timing helpers (CUDA sources only).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "kmeans.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n  in: %s\n",         \
                         __FILE__, __LINE__, cudaGetErrorString(err_), #call);  \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

// Catches launch-configuration errors without forcing a device sync.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

inline int ceil_div(long long a, long long b) { return static_cast<int>((a + b - 1) / b); }

// Records CUDA events on the default stream at phase boundaries. Events are
// read once at the end, so timing adds no host synchronization between kernels.
//
// Event layout:
//   [0]            before the H2D copies
//   [1]            after the H2D copies
//   [2]            after one-time preprocessing (= start of iteration 0)
//   [3 + 2*it]     after the assignment step of iteration `it`
//   [4 + 2*it]     after the update step of iteration `it`
//   [3 + 2*iters]  after the D2H copies
class PhaseTimer {
public:
    explicit PhaseTimer(int iters) : iters_(iters), ev_(2 * iters + 4) {
        for (auto& e : ev_) CUDA_CHECK(cudaEventCreate(&e));
    }
    ~PhaseTimer() {
        for (auto& e : ev_) cudaEventDestroy(e);
    }
    PhaseTimer(const PhaseTimer&) = delete;
    PhaseTimer& operator=(const PhaseTimer&) = delete;

    void start()              { record(0); }
    void after_h2d()          { record(1); }
    void after_prep()         { record(2); }
    void after_assign(int it) { record(3 + 2 * it); }
    void after_update(int it) { record(4 + 2 * it); }
    void after_d2h()          { record(3 + 2 * iters_); }

    GpuTimes collect() {
        CUDA_CHECK(cudaEventSynchronize(ev_.back()));
        GpuTimes t;
        t.h2d_ms = elapsed(0, 1);
        t.prep_ms = elapsed(1, 2);
        for (int it = 0; it < iters_; ++it) {
            t.assign_ms += elapsed(2 + 2 * it, 3 + 2 * it);
            t.update_ms += elapsed(3 + 2 * it, 4 + 2 * it);
        }
        t.d2h_ms = elapsed(2 + 2 * iters_, 3 + 2 * iters_);
        t.total_ms = elapsed(0, 3 + 2 * iters_);
        return t;
    }

private:
    void record(int i) { CUDA_CHECK(cudaEventRecord(ev_[i])); }
    float elapsed(int a, int b) {
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_[a], ev_[b]));
        return ms;
    }

    int iters_;
    std::vector<cudaEvent_t> ev_;
};

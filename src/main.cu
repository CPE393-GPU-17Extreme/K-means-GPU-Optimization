// main.cu - command-line driver: builds the input, runs the selected
// implementations, verifies GPU results against the CPU reference, and
// reports timing statistics.
//
// Run `kmeans --help` for options. Exit codes: 0 success, 1 runtime/CUDA
// error, 2 bad arguments, 3 a GPU result failed verification.
#include "cuda_utils.h"
#include "kmeans.h"
#include "verify.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------- options --

struct Options {
    int N = 100000;
    int D = 16;
    int K = 16;
    int iters = 20;
    int repeat = 5;
    int warmup = 1;
    uint64_t seed = 42;
    double sigma = 1.0;
    std::string impl = "all";  // cpu | baseline | opt | all
    std::string input;         // optional CSV file of points
    bool verify = true;
    bool csv = false;
    bool csv_header = false;
    double tie_tol = 1e-5;     // near-tie tolerance for the assignment check
    double update_tol = 1e-4;  // max relative error of centroids vs. mean of labels
    double inertia_tol = 1e-3;  // max relative inertia difference vs. the CPU run
};

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --impl NAME        cpu | baseline | opt | all (default: all = baseline + opt)\n"
        "  --n N              number of points (default 100000)\n"
        "  --d D              dimensions (default 16)\n"
        "  --k K              clusters (default 16)\n"
        "  --iters I          K-means iterations, fixed count (default 20)\n"
        "  --repeat R         timed GPU runs per implementation (default 5)\n"
        "  --warmup W         untimed GPU runs before timing (default 1)\n"
        "  --seed S           RNG seed for data and initial centroids (default 42)\n"
        "  --sigma X          std-dev of each synthetic blob (default 1.0)\n"
        "  --input FILE       load points from CSV (one point per line); overrides --n/--d\n"
        "  --no-verify        skip the CPU reference and the correctness checks\n"
        "  --tie-tol X        near-tie tolerance for the assignment check (default 1e-5)\n"
        "  --update-tol X     max relative error, centroids vs. mean of labels (default 1e-4)\n"
        "  --inertia-tol X    max relative inertia difference vs. CPU (default 1e-3)\n"
        "  --csv              print CSV rows on stdout, human-readable log on stderr\n"
        "  --csv-header       with --csv, print the CSV header row first\n"
        "  --help             show this message\n",
        prog);
}

bool parse_args(int argc, char** argv, Options* o) {
    for (int a = 1; a < argc; ++a) {
        const std::string arg = argv[a];
        auto next = [&](const char* name) -> const char* {
            if (a + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++a];
        };
        if (arg == "--help" || arg == "-h") { print_usage(argv[0]); std::exit(0); }
        else if (arg == "--impl") o->impl = next("--impl");
        else if (arg == "--n") o->N = std::atoi(next("--n"));
        else if (arg == "--d") o->D = std::atoi(next("--d"));
        else if (arg == "--k") o->K = std::atoi(next("--k"));
        else if (arg == "--iters") o->iters = std::atoi(next("--iters"));
        else if (arg == "--repeat") o->repeat = std::atoi(next("--repeat"));
        else if (arg == "--warmup") o->warmup = std::atoi(next("--warmup"));
        else if (arg == "--seed") o->seed = std::strtoull(next("--seed"), nullptr, 10);
        else if (arg == "--sigma") o->sigma = std::atof(next("--sigma"));
        else if (arg == "--input") o->input = next("--input");
        else if (arg == "--no-verify") o->verify = false;
        else if (arg == "--tie-tol") o->tie_tol = std::atof(next("--tie-tol"));
        else if (arg == "--update-tol") o->update_tol = std::atof(next("--update-tol"));
        else if (arg == "--inertia-tol") o->inertia_tol = std::atof(next("--inertia-tol"));
        else if (arg == "--csv") o->csv = true;
        else if (arg == "--csv-header") o->csv_header = true;
        else {
            std::fprintf(stderr, "unknown option: %s (see --help)\n", arg.c_str());
            return false;
        }
    }
    if (o->impl != "cpu" && o->impl != "baseline" && o->impl != "opt" && o->impl != "all") {
        std::fprintf(stderr, "--impl must be cpu, baseline, opt or all\n");
        return false;
    }
    if (o->iters < 1 || o->repeat < 1 || o->warmup < 0 || o->K < 1) {
        std::fprintf(stderr, "--iters, --repeat and --k must be >= 1; --warmup >= 0\n");
        return false;
    }
    if (o->input.empty() && (o->N < 1 || o->D < 1)) {
        std::fprintf(stderr, "--n and --d must be >= 1\n");
        return false;
    }
    return true;
}

// ------------------------------------------------------------------- data --

// SplitMix64: tiny, fast, and identical on every compiler and OS, so a given
// seed reproduces the same dataset on Windows and Linux (std::*_distribution
// output is implementation-defined and would not).
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {  // Box-Muller
        const double kTwoPi = 6.283185307179586;
        double u1 = uniform();
        if (u1 < 1e-300) u1 = 1e-300;
        const double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
    }
};

// K Gaussian blobs with centers uniform in [-10, 10]^D.
std::vector<float> make_blobs(int N, int D, int K, double sigma, Rng& rng) {
    std::vector<double> centers(static_cast<size_t>(K) * D);
    for (auto& c : centers) c = -10.0 + 20.0 * rng.uniform();
    std::vector<float> pts(static_cast<size_t>(N) * D);
    for (int i = 0; i < N; ++i) {
        const int b = static_cast<int>(rng.next() % static_cast<uint64_t>(K));
        for (int d = 0; d < D; ++d) {
            pts[static_cast<size_t>(i) * D + d] = static_cast<float>(
                centers[static_cast<size_t>(b) * D + d] + sigma * rng.normal());
        }
    }
    return pts;
}

// Reads one point per line, comma-separated. Lines that do not parse as
// numbers (e.g. a header) are skipped. All rows must have the same width.
bool load_csv(const std::string& path, std::vector<float>* pts, int* N, int* D) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        return false;
    }
    pts->clear();
    int width = -1;
    long long rows = 0;
    std::string line, cell;
    std::vector<float> row;
    while (std::getline(in, line)) {
        row.clear();
        std::stringstream ss(line);
        bool ok = true;
        while (std::getline(ss, cell, ',')) {
            char* end = nullptr;
            const float v = std::strtof(cell.c_str(), &end);
            if (end == cell.c_str()) { ok = false; break; }
            row.push_back(v);
        }
        if (!ok || row.empty()) continue;
        if (width < 0) width = static_cast<int>(row.size());
        if (static_cast<int>(row.size()) != width) {
            std::fprintf(stderr, "%s: row %lld has %zu values, expected %d\n", path.c_str(),
                         rows + 1, row.size(), width);
            return false;
        }
        pts->insert(pts->end(), row.begin(), row.end());
        ++rows;
    }
    if (rows == 0) {
        std::fprintf(stderr, "%s: no numeric rows found\n", path.c_str());
        return false;
    }
    *N = static_cast<int>(rows);
    *D = width;
    return true;
}

// Forgy initialization: K distinct points chosen at random.
std::vector<float> pick_initial_centroids(const std::vector<float>& pts, int N, int D, int K,
                                          Rng& rng) {
    std::vector<int> chosen;
    chosen.reserve(K);
    while (static_cast<int>(chosen.size()) < K) {
        const int idx = static_cast<int>(rng.next() % static_cast<uint64_t>(N));
        if (std::find(chosen.begin(), chosen.end(), idx) == chosen.end()) chosen.push_back(idx);
    }
    std::vector<float> init(static_cast<size_t>(K) * D);
    for (int k = 0; k < K; ++k) {
        std::copy_n(pts.data() + static_cast<size_t>(chosen[k]) * D, D,
                    init.data() + static_cast<size_t>(k) * D);
    }
    return init;
}

// ------------------------------------------------------------- statistics --

struct Stat {
    double mean = 0.0, stddev = 0.0, min = 0.0;
};

Stat stats(const std::vector<double>& v) {
    Stat s;
    if (v.empty()) return s;
    s.min = *std::min_element(v.begin(), v.end());
    for (double x : v) s.mean += x;
    s.mean /= v.size();
    if (v.size() > 1) {
        double acc = 0.0;
        for (double x : v) acc += (x - s.mean) * (x - s.mean);
        s.stddev = std::sqrt(acc / (v.size() - 1));  // sample std-dev
    }
    return s;
}

const char* kCsvHeader =
    "impl,N,D,K,iters,repeat,h2d_ms,prep_ms,assign_ms,update_ms,d2h_ms,"
    "loop_ms,loop_std_ms,total_ms,total_std_ms,total_min_ms,verify,"
    "step_wrong,step_near_tie,update_err,inertia_rel_diff,max_centroid_err,label_mismatch,inertia";

void print_device_info(FILE* log) {
    int dev = 0, driver = 0, runtime = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    std::fprintf(log, "GPU %d: %s | CC %d.%d | %d SMs | %.1f GB | smem/block opt-in %zu KB\n",
                 dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                 prop.totalGlobalMem / 1073741824.0, prop.sharedMemPerBlockOptin / 1024);
    std::fprintf(log, "CUDA driver %d.%d | runtime %d.%d\n", driver / 1000, (driver % 100) / 10,
                 runtime / 1000, (runtime % 100) / 10);
}

using GpuFn = void (*)(const float*, int, int, int, int, const float*, float*, int*, GpuTimes*);

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse_args(argc, argv, &o)) return 2;
    FILE* log = o.csv ? stderr : stdout;

    // Input data.
    Rng rng(o.seed);
    std::vector<float> points;
    if (!o.input.empty()) {
        if (!load_csv(o.input, &points, &o.N, &o.D)) return 1;
        std::fprintf(log, "Loaded %s: N=%d D=%d\n", o.input.c_str(), o.N, o.D);
    } else {
        points = make_blobs(o.N, o.D, o.K, o.sigma, rng);
    }
    if (o.K > o.N) {
        std::fprintf(stderr, "K (%d) must not exceed N (%d)\n", o.K, o.N);
        return 2;
    }
    const std::vector<float> init = pick_initial_centroids(points, o.N, o.D, o.K, rng);
    std::fprintf(log, "K-means: N=%d D=%d K=%d iters=%d seed=%llu\n", o.N, o.D, o.K, o.iters,
                 static_cast<unsigned long long>(o.seed));

    std::vector<const char*> gpu_impls;
    if (o.impl == "baseline" || o.impl == "all") gpu_impls.push_back("baseline");
    if (o.impl == "opt" || o.impl == "all") gpu_impls.push_back("opt");
    const bool run_cpu = (o.impl == "cpu") || (o.verify && !gpu_impls.empty());

    if (o.csv && o.csv_header) std::printf("%s\n", kCsvHeader);

    // CPU reference (timed once; it is too slow to repeat at large N).
    const size_t KD = static_cast<size_t>(o.K) * o.D;
    std::vector<float> ref_cents(KD);
    std::vector<int> ref_labels(o.N);
    double ref_inertia = 0.0;
    if (run_cpu) {
        const auto t0 = std::chrono::steady_clock::now();
        kmeans_cpu(points.data(), o.N, o.D, o.K, o.iters, init.data(), ref_cents.data(),
                   ref_labels.data());
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ref_inertia = inertia(points.data(), ref_cents.data(), ref_labels.data(), o.N, o.D);
        std::fprintf(log, "[cpu]      total %10.3f ms | inertia %.6e\n", ms, ref_inertia);
        if (o.csv) {
            std::printf("cpu,%d,%d,%d,%d,1,0,0,0,0,0,%.4f,0,%.4f,0,%.4f,REF,0,0,0,0,0,0,%.8e\n",
                        o.N, o.D, o.K, o.iters, ms, ms, ms, ref_inertia);
        }
    }

    if (gpu_impls.empty()) return 0;

    print_device_info(log);
    if (o.verify) {
        std::fprintf(log,
                     "Verification (see include/verify.h):\n"
                     "  step check, 1 iteration from the shared initial centroids: every label is\n"
                     "    nearest or a near-tie (scaled gap <= %.0e); centroids match the mean of\n"
                     "    their labels (rel err <= %.0e)\n"
                     "  full run: centroids match the mean of their labels (<= %.0e); inertia\n"
                     "    matches the CPU reference (rel diff <= %.0e)\n",
                     o.tie_tol, o.update_tol, o.update_tol, o.inertia_tol);
    }

    bool all_pass = true;
    for (const char* name : gpu_impls) {
        const bool is_opt = std::strcmp(name, "opt") == 0;
        if (is_opt) {
            std::string why;
            if (!kmeans_opt_supported(o.K, o.D, &why)) {
                std::fprintf(stderr, "[opt] skipped: %s\n", why.c_str());
                continue;
            }
        }
        const GpuFn fn = is_opt ? kmeans_gpu_opt : kmeans_gpu_baseline;

        std::vector<float> cents(KD);
        std::vector<int> labels(o.N);
        GpuTimes t;

        // Step check: one iteration from the initial centroids, untimed.
        AssignCheck step;
        double step_update_err = 0.0;
        bool step_ok = true;
        if (o.verify) {
            fn(points.data(), o.N, o.D, o.K, 1, init.data(), cents.data(), labels.data(), &t);
            step = check_assignment(points.data(), init.data(), labels.data(), o.N, o.D, o.K,
                                    o.tie_tol);
            step_update_err = check_update(points.data(), labels.data(), cents.data(),
                                           init.data(), o.N, o.D, o.K);
            step_ok = step.wrong == 0 && step_update_err <= o.update_tol;
            std::fprintf(log,
                         "[%-8s] step check: labels exact %lld, near-tie %lld, wrong %lld "
                         "(worst gap %.2e) | centroid vs mean %.2e -> %s\n",
                         name, step.exact, step.near_tie, step.wrong, step.worst_gap,
                         step_update_err, step_ok ? "OK" : "FAIL");
        }

        for (int w = 0; w < o.warmup; ++w) {
            fn(points.data(), o.N, o.D, o.K, o.iters, init.data(), cents.data(), labels.data(), &t);
        }

        std::vector<double> h2d, prep, assign, update, d2h, loop, total;
        double worst_update_err = 0.0, worst_inertia_diff = 0.0;
        double worst_centroid_err = 0.0, worst_mismatch = 0.0, last_inertia = 0.0;
        for (int r = 0; r < o.repeat; ++r) {
            fn(points.data(), o.N, o.D, o.K, o.iters, init.data(), cents.data(), labels.data(), &t);
            h2d.push_back(t.h2d_ms);
            prep.push_back(t.prep_ms);
            assign.push_back(t.assign_ms);
            update.push_back(t.update_ms);
            d2h.push_back(t.d2h_ms);
            loop.push_back(static_cast<double>(t.assign_ms) + t.update_ms);
            total.push_back(t.total_ms);

            // Float atomics make every run slightly different, so check all of them.
            last_inertia = inertia(points.data(), cents.data(), labels.data(), o.N, o.D);
            if (o.verify) {
                worst_update_err = std::max(
                    worst_update_err, check_update(points.data(), labels.data(), cents.data(),
                                                   nullptr, o.N, o.D, o.K));
                worst_inertia_diff = std::max(
                    worst_inertia_diff, std::fabs(last_inertia - ref_inertia) / ref_inertia);
                worst_centroid_err = std::max(
                    worst_centroid_err, max_rel_diff(cents.data(), ref_cents.data(), KD));
                worst_mismatch = std::max(
                    worst_mismatch, label_mismatch(labels.data(), ref_labels.data(), o.N));
            }
        }

        const bool pass = step_ok && worst_update_err <= o.update_tol &&
                          worst_inertia_diff <= o.inertia_tol;
        const char* verdict = !o.verify ? "SKIP" : (pass ? "PASS" : "FAIL");
        if (o.verify && !pass) all_pass = false;

        const Stat s_loop = stats(loop), s_total = stats(total);
        std::fprintf(log,
                     "[%-8s] total %10.3f ms (sd %.3f, min %.3f) | loop %10.3f ms (sd %.3f) | "
                     "h2d %.3f prep %.3f assign %.3f update %.3f d2h %.3f\n",
                     name, s_total.mean, s_total.stddev, s_total.min, s_loop.mean, s_loop.stddev,
                     stats(h2d).mean, stats(prep).mean, stats(assign).mean, stats(update).mean,
                     stats(d2h).mean);
        if (o.verify) {
            std::fprintf(log,
                         "[%-8s] full run: centroid vs mean %.2e | inertia diff vs CPU %.2e | "
                         "info: centroid err vs CPU %.2e, label mismatch %.4f%%\n",
                         name, worst_update_err, worst_inertia_diff, worst_centroid_err,
                         100.0 * worst_mismatch);
        }
        std::fprintf(log, "[%-8s] verify %s | inertia %.6e\n", name, verdict, last_inertia);
        if (o.csv) {
            std::printf("%s,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                        "%s,%lld,%lld,%.4e,%.4e,%.4e,%.6f,%.8e\n",
                        name, o.N, o.D, o.K, o.iters, o.repeat, stats(h2d).mean, stats(prep).mean,
                        stats(assign).mean, stats(update).mean, stats(d2h).mean, s_loop.mean,
                        s_loop.stddev, s_total.mean, s_total.stddev, s_total.min, verdict,
                        step.wrong, step.near_tie, worst_update_err, worst_inertia_diff,
                        worst_centroid_err, worst_mismatch, last_inertia);
        }
    }
    return all_pass ? 0 : 3;
}

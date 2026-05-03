#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include "bptree.hpp"
#include "rmi.hpp"

#if defined(__APPLE__)
#include <pthread.h>
#endif

using Clock = std::chrono::steady_clock;
using NS    = std::chrono::nanoseconds;

static inline int64_t now_ns() {
    return std::chrono::duration_cast<NS>(Clock::now().time_since_epoch()).count();
}

static void pin_to_core() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 0) return (v[n/2 - 1] + v[n/2]) / 2.0;
    return v[n/2];
}

static double percentile(std::vector<double>& v, double p) {
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(p / 100.0 * (double)v.size());
    if (idx >= v.size()) idx = v.size() - 1;
    return v[idx];
}

static double mean_of(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return s / v.size();
}

static double stddev(const std::vector<double>& v) {
    double m = mean_of(v);
    double sq = 0;
    for (double x : v) sq += (x - m) * (x - m);
    return std::sqrt(sq / v.size());
}

static std::vector<int64_t> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "ERROR: cannot open " << path << "\n"; std::exit(1); }
    auto bytes = (size_t)f.tellg();
    f.seekg(0);
    std::vector<int64_t> buf(bytes / sizeof(int64_t));
    f.read(reinterpret_cast<char*>(buf.data()), (long)bytes);
    return buf;
}

static std::vector<std::pair<int64_t,int64_t>> read_range_bin(const std::string& path) {
    auto raw = read_bin(path);
    std::vector<std::pair<int64_t,int64_t>> out;
    out.reserve(raw.size() / 2);
    for (size_t i = 0; i + 1 < raw.size(); i += 2)
        out.push_back({raw[i], raw[i+1]});
    return out;
}

// Flush CPU caches by touching a large buffer that exceeds the last-level cache.
// This ensures both structures start timed runs from the same cold-cache state
// for the index data (the warmup inside time_batch then brings only the tested
// structure's working set back into cache before the timed trials).
static void flush_cache() {
    // 64 MB is larger than any Apple M1/M2/M3 LLC (12–24 MB).
    static constexpr size_t FLUSH_BYTES = 64ULL * 1024 * 1024;
    static std::vector<char> buf(FLUSH_BYTES, 1);
    volatile char sink = 0;
    for (size_t i = 0; i < FLUSH_BYTES; i += 64) sink ^= buf[i];
    (void)sink;
}

// CPU burn-in: run a tight loop long enough for the CPU to reach stable
// performance frequency before any timed measurement starts.
static void cpu_warmup() {
    volatile uint64_t x = 1;
    auto deadline = Clock::now() + std::chrono::milliseconds(500);
    while (Clock::now() < deadline) {
        for (int i = 0; i < 10000; ++i) x = x * 6364136223846793005ULL + 1;
    }
    (void)x;
}

struct BenchResult {
    std::string dataset;
    std::string structure;
    size_t      n_keys;
    double      build_ms;
    double      point_mean_ns;
    double      point_median_ns;
    double      point_p99_ns;
    double      point_stddev_ns;
    double      range_mean_ns;
    double      range_median_ns;
    double      range_p99_ns;
    double      range_stddev_ns;
    // Explicit structural memory (no RSS — RSS is unreliable when the allocator
    // reuses pages freed by the previous structure in the same process).
    // For B+Tree: sum of all allocated node bytes (tracked during insert).
    // For RMI:    model weights + the sorted keys array it requires in memory.
    size_t      memory_bytes;
    int         rmi_max_error;
    int         num_leaves;
};

static constexpr int N_TRIALS      = 15;
static constexpr int BATCH_REPEATS = 3;

template<typename QueryFn>
static std::vector<double> time_batch(size_t batch_size, QueryFn fn) {
    fn(); // warm-up
    std::vector<double> per_op_ns(N_TRIALS);
    for (int t = 0; t < N_TRIALS; ++t) {
        int64_t t0 = now_ns();
        for (int r = 0; r < BATCH_REPEATS; ++r) fn();
        int64_t t1 = now_ns();
        per_op_ns[t] = (double)(t1 - t0) / ((double)batch_size * BATCH_REPEATS);
    }
    return per_op_ns;
}

static BenchResult bench_bptree(
    const std::string& name,
    const std::vector<int64_t>& keys,
    const std::vector<int64_t>& point_q,
    const std::vector<std::pair<int64_t,int64_t>>& range_q)
{
    BenchResult r;
    r.dataset       = name;
    r.structure     = "BPTree";
    r.n_keys        = keys.size();
    r.rmi_max_error = -1;
    r.num_leaves    = -1;

    int64_t t0 = now_ns();
    bpt::BPTree tree;
    for (int64_t k : keys) tree.insert(k);
    int64_t t1 = now_ns();

    r.build_ms     = (double)(t1 - t0) / 1e6;
    // Use the tree's own byte counter — RSS delta is unreliable because the
    // allocator reuses OS pages freed by the previous structure in the same
    // process run, which makes RSS deltas near-zero for all but the first build.
    r.memory_bytes = tree.memory_bytes();

    {
        volatile bool sink = false;
        flush_cache();
        auto fn = [&]() { for (int64_t q : point_q) sink ^= tree.find(q); };
        auto trials = time_batch(point_q.size(), fn);
        (void)sink;
        r.point_mean_ns   = mean_of(trials);
        r.point_median_ns = median(trials);
        r.point_p99_ns    = percentile(trials, 99);
        r.point_stddev_ns = stddev(trials);
    }

    {
        volatile int64_t sink = 0;
        flush_cache();
        auto fn = [&]() {
            for (auto& qr : range_q) {
                int64_t lo = qr.first, hi = qr.second;
                const bpt::LeafNode* leaf = tree.lower_bound(lo);
                int cnt = 0;
                while (leaf) {
                    bool done = false;
                    for (int i = 0; i < leaf->n; ++i) {
                        if (leaf->keys[i] > hi) { done = true; break; }
                        if (leaf->keys[i] >= lo) ++cnt;
                    }
                    if (done) break;
                    leaf = leaf->next;
                }
                sink += cnt;
            }
        };
        auto trials = time_batch(range_q.size(), fn);
        (void)sink;
        r.range_mean_ns   = mean_of(trials);
        r.range_median_ns = median(trials);
        r.range_p99_ns    = percentile(trials, 99);
        r.range_stddev_ns = stddev(trials);
    }

    return r;
}

static BenchResult bench_rmi(
    const std::string& name,
    const std::vector<int64_t>& keys,
    const std::vector<int64_t>& point_q,
    const std::vector<std::pair<int64_t,int64_t>>& range_q,
    int num_leaves)
{
    BenchResult r;
    r.dataset    = name;
    r.structure  = "RMI";
    r.n_keys     = keys.size();
    r.num_leaves = num_leaves;

    int64_t t0 = now_ns();
    rmi::RMI idx;
    idx.build(keys, num_leaves);
    int64_t t1 = now_ns();

    r.build_ms      = (double)(t1 - t0) / 1e6;
    r.rmi_max_error = idx.max_error();
    // model_bytes() now includes the owned sorted keys array + model weights
    // + both buffers (insert and delete).  No external addition needed.
    r.memory_bytes  = (size_t)idx.model_bytes();

    {
        volatile bool sink = false;
        flush_cache();
        auto fn = [&]() { for (int64_t q : point_q) sink ^= idx.find(q); };
        auto trials = time_batch(point_q.size(), fn);
        (void)sink;
        r.point_mean_ns   = mean_of(trials);
        r.point_median_ns = median(trials);
        r.point_p99_ns    = percentile(trials, 99);
        r.point_stddev_ns = stddev(trials);
    }

    {
        volatile int sink2 = 0;
        flush_cache();
        auto fn = [&]() {
            for (auto& qr : range_q)
                sink2 += idx.range_count(qr.first, qr.second);
        };
        auto trials = time_batch(range_q.size(), fn);
        (void)sink2;
        r.range_mean_ns   = mean_of(trials);
        r.range_median_ns = median(trials);
        r.range_p99_ns    = percentile(trials, 99);
        r.range_stddev_ns = stddev(trials);
    }

    return r;
}

static void write_csv(const std::vector<BenchResult>& results, const std::string& path) {
    std::ofstream f(path);
    f << "dataset,structure,build_ms,"
         "point_median_ns,point_p99_ns,"
         "range_median_ns,range_p99_ns,"
         "memory_kb\n";
    for (auto& res : results) {
        f << res.dataset          << ","
          << res.structure        << ","
          << res.build_ms         << ","
          << res.point_median_ns  << ","
          << res.point_p99_ns     << ","
          << res.range_median_ns  << ","
          << res.range_p99_ns     << ","
          << res.memory_bytes / 1024 << "\n";
    }
    std::cout << "Results written to " << path << "\n";
}

static int choose_num_leaves(size_t n_keys) {
    int nl = (int)std::sqrt((double)n_keys);
    nl = std::max(100, std::min(10000, (nl / 100) * 100));
    return nl;
}

int main(int argc, char** argv) {
    pin_to_core();

    std::string data_dir = "data";
    if (argc > 1) data_dir = argv[1];

    std::filesystem::create_directories("results");

    // Burn-in: bring CPU to stable operating frequency before any measurement.
    std::cout << "CPU warm-up (500 ms)...\n";
    cpu_warmup();

    struct DatasetSpec {
        std::string name, keys_file, point_file, range_file;
    };

    std::vector<DatasetSpec> datasets = {
        { "uniform",
          data_dir + "/uniform_1M.bin",
          data_dir + "/point_queries_uniform_100K.bin",
          data_dir + "/range_queries_uniform_10K.bin" },
        { "lognormal",
          data_dir + "/lognormal_1M.bin",
          data_dir + "/point_queries_lognormal_100K.bin",
          data_dir + "/range_queries_lognormal_10K.bin" },
    };

    std::string taxi_path = data_dir + "/pickup_time.bin";
    if (std::filesystem::exists(taxi_path)) {
        datasets.push_back({ "nyc_taxi", taxi_path,
            data_dir + "/point_queries_nyc_100K.bin",
            data_dir + "/range_queries_nyc_10K.bin" });
    } else {
        std::cout << "Note: NYC Taxi not found - skipping.\n";
    }

    std::cout << "Methodology: batch-timed (" << BATCH_REPEATS << " repeats/trial), "
              << "cache-flushed between structures, "
              << "median of " << N_TRIALS << " trials\n"
              << "Memory: B+Tree = node-tracked bytes; "
              << "RMI = model weights + owned keys array (via model_bytes())\n\n";

    std::vector<BenchResult> all_results;

    for (auto& ds : datasets) {
        if (!std::filesystem::exists(ds.keys_file)) {
            std::cout << "Skipping " << ds.name << " (not found)\n";
            continue;
        }

        std::cout << "=== Dataset: " << ds.name << " ===\n";
        auto keys = read_bin(ds.keys_file);
        std::sort(keys.begin(), keys.end());
        std::cout << "  Keys: " << keys.size() << "\n";

        std::vector<int64_t> point_q;
        if (std::filesystem::exists(ds.point_file)) {
            point_q = read_bin(ds.point_file);
        } else {
            std::mt19937_64 rng(42);
            std::uniform_int_distribution<size_t> dist(0, keys.size()-1);
            point_q.resize(100000);
            for (auto& q : point_q) q = keys[dist(rng)];
        }

        std::vector<std::pair<int64_t,int64_t>> range_q;
        if (std::filesystem::exists(ds.range_file)) {
            range_q = read_range_bin(ds.range_file);
        } else {
            std::mt19937_64 rng(42);
            int64_t kmin = keys.front(), kmax = keys.back();
            int64_t width = (kmax - kmin) / 100;
            std::uniform_int_distribution<int64_t> dist(kmin, kmax - width);
            range_q.reserve(10000);
            for (int i = 0; i < 10000; ++i) {
                int64_t lo = dist(rng);
                range_q.push_back({lo, lo + width});
            }
        }

        int num_leaves = choose_num_leaves(keys.size());
        std::cout << "  Queries: " << point_q.size() << " point, "
                  << range_q.size() << " range  |  RMI leaves: " << num_leaves << "\n";

        std::cout << "  [1/2] B+ Tree..."; std::cout.flush();
        auto rb = bench_bptree(ds.name, keys, point_q, range_q);
        printf(" done\n"
               "        build=%.1f ms | mem=%zu KB\n"
               "        point  mean=%.1f  median=%.1f  p99=%.1f  sd=%.1f ns\n"
               "        range  mean=%.1f  median=%.1f  p99=%.1f  sd=%.1f ns\n",
               rb.build_ms, rb.memory_bytes / 1024,
               rb.point_mean_ns, rb.point_median_ns, rb.point_p99_ns, rb.point_stddev_ns,
               rb.range_mean_ns, rb.range_median_ns, rb.range_p99_ns, rb.range_stddev_ns);
        all_results.push_back(rb);

        std::cout << "  [2/2] RMI...    "; std::cout.flush();
        auto rr = bench_rmi(ds.name, keys, point_q, range_q, num_leaves);
        printf(" done\n"
               "        build=%.1f ms | eps=%d | mem=%zu KB\n"
               "        point  mean=%.1f  median=%.1f  p99=%.1f  sd=%.1f ns\n"
               "        range  mean=%.1f  median=%.1f  p99=%.1f  sd=%.1f ns\n\n",
               rr.build_ms, rr.rmi_max_error, rr.memory_bytes / 1024,
               rr.point_mean_ns, rr.point_median_ns, rr.point_p99_ns, rr.point_stddev_ns,
               rr.range_mean_ns, rr.range_median_ns, rr.range_p99_ns, rr.range_stddev_ns);
        all_results.push_back(rr);
    }

    write_csv(all_results, "results/benchmark_results.csv");
    std::cout << "Done.\n";
    return 0;
}

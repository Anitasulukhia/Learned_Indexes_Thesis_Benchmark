

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#endif

#include "rmi.hpp"
#include "rmi_dedup.hpp"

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


static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 0) ? (v[n/2-1] + v[n/2]) / 2.0 : v[n/2];
}

static double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(p / 100.0 * v.size());
    if (idx >= v.size()) idx = v.size() - 1;
    return v[idx];
}


static std::vector<int64_t> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "ERROR: cannot open " << path << "\n"; std::exit(1); }
    auto bytes = static_cast<size_t>(f.tellg()); f.seekg(0);
    std::vector<int64_t> buf(bytes / sizeof(int64_t));
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<long>(bytes));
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


static void flush_cache() {
    static constexpr size_t SZ = 64ULL * 1024 * 1024;
    static std::vector<char> buf(SZ, 1);
    volatile char sink = 0;
    for (size_t i = 0; i < SZ; i += 64) sink ^= buf[i];
    (void)sink;
}

static void cpu_warmup() {
    volatile uint64_t x = 1;
    auto deadline = Clock::now() + std::chrono::milliseconds(500);
    while (Clock::now() < deadline)
        for (int i = 0; i < 10000; ++i) x = x * 6364136223846793005ULL + 1;
    (void)x;
}


static constexpr int N_TRIALS      = 15;
static constexpr int BATCH_REPEATS = 3;

template<typename Fn>
static std::vector<double> time_batch(size_t batch_size, Fn fn) {
    fn(); // warmup pass
    std::vector<double> per_op_ns(N_TRIALS);
    for (int t = 0; t < N_TRIALS; ++t) {
        int64_t t0 = now_ns();
        for (int r = 0; r < BATCH_REPEATS; ++r) fn();
        int64_t t1 = now_ns();
        per_op_ns[t] = static_cast<double>(t1 - t0)
                     / (static_cast<double>(batch_size) * BATCH_REPEATS);
    }
    return per_op_ns;
}


struct DedupResult {
    std::string structure;
    double      build_ms;
    int         n_keys_stored; // 1M for standard, ~96K for dedup
    int         max_error;
    double      point_median_ns;
    double      point_p99_ns;
    double      range_median_ns;
    double      range_p99_ns;
    long        memory_kb;
};

static int choose_leaves(size_t n) {
    int nl = static_cast<int>(std::sqrt(static_cast<double>(n)));
    return std::max(100, std::min(10000, (nl / 100) * 100));
}


static DedupResult bench_rmi_standard(
    const std::vector<int64_t>&                  keys,
    const std::vector<int64_t>&                  point_q,
    const std::vector<std::pair<int64_t,int64_t>>& range_q)
{
    DedupResult r{};
    r.structure = "RMI_standard";

    int64_t t0 = now_ns();
    rmi::RMI idx;
    idx.build(keys, choose_leaves(keys.size()));
    r.build_ms      = static_cast<double>(now_ns() - t0) / 1e6;
    r.n_keys_stored = idx.key_count();
    r.max_error     = idx.max_error();
    r.memory_kb     = idx.model_bytes() / 1024;

    // Point queries — count_key()
    {
        volatile int sink = 0;
        flush_cache();
        auto trials = time_batch(point_q.size(), [&](){
            for (int64_t q : point_q) sink += idx.count_key(q);
        });
        (void)sink;
        r.point_median_ns = median_of(trials);
        r.point_p99_ns    = percentile(trials, 99);
    }

    // Range queries
    {
        volatile int sink = 0;
        flush_cache();
        auto trials = time_batch(range_q.size(), [&](){
            for (auto [lo, hi] : range_q) sink += idx.range_count(lo, hi);
        });
        (void)sink;
        r.range_median_ns = median_of(trials);
        r.range_p99_ns    = percentile(trials, 99);
    }

    return r;
}


static DedupResult bench_rmi_dedup(
    const std::vector<int64_t>&                  keys,
    const std::vector<int64_t>&                  point_q,
    const std::vector<std::pair<int64_t,int64_t>>& range_q)
{
    DedupResult r{};
    r.structure = "RMI_dedup";

    int64_t t0 = now_ns();
    rmi::RMI_Dedup idx;
    idx.build(keys); // leaf count auto-chosen from n_distinct
    r.build_ms      = static_cast<double>(now_ns() - t0) / 1e6;
    r.n_keys_stored = idx.n_distinct();
    r.max_error     = idx.max_error();
    r.memory_kb     = idx.model_bytes() / 1024;

    // Point queries — count_key()
    {
        volatile int sink = 0;
        flush_cache();
        auto trials = time_batch(point_q.size(), [&](){
            for (int64_t q : point_q) sink += idx.count_key(q);
        });
        (void)sink;
        r.point_median_ns = median_of(trials);
        r.point_p99_ns    = percentile(trials, 99);
    }

    // Range queries
    {
        volatile int sink = 0;
        flush_cache();
        auto trials = time_batch(range_q.size(), [&](){
            for (auto [lo, hi] : range_q) sink += idx.range_count(lo, hi);
        });
        (void)sink;
        r.range_median_ns = median_of(trials);
        r.range_p99_ns    = percentile(trials, 99);
    }

    return r;
}


static void print_result(const DedupResult& r) {
    std::cout << "  structure     : " << r.structure      << "\n"
              << "  build         : " << r.build_ms       << " ms\n"
              << "  keys stored   : " << r.n_keys_stored  << "\n"
              << "  max_error     : " << r.max_error       << "\n"
              << "  point median  : " << r.point_median_ns << " ns\n"
              << "  point p99     : " << r.point_p99_ns    << " ns\n"
              << "  range median  : " << r.range_median_ns << " ns\n"
              << "  range p99     : " << r.range_p99_ns    << " ns\n"
              << "  memory        : " << r.memory_kb       << " KB\n\n";
}


int main() {
    namespace fs = std::filesystem;

    pin_to_core();
    cpu_warmup();

    const std::string DATA_DIR    = "../data";
    const std::string RESULTS_DIR = "../results";
    fs::create_directories(RESULTS_DIR);

    const std::string keys_file  = DATA_DIR + "/duplicate_1M.bin";
    const std::string point_file = DATA_DIR + "/point_queries_duplicate_20K.bin";
    const std::string range_file = DATA_DIR + "/range_queries_duplicate_2K.bin";

    if (!fs::exists(keys_file)) {
        std::cerr << "ERROR: " << keys_file
                  << " not found — run generate_keys_datasets.py first.\n";
        return 1;
    }

    std::cout << "=== RMI_Dedup Benchmark: duplicate_1M (90% duplication) ===\n\n"
              << "Comparing standard RMI (trained on all 1M keys) vs RMI_Dedup\n"
              << "(trained on ~96K distinct keys + parallel count array).\n"
              << "Point queries use count_key() — returns the count of all\n"
              << "matching records, the correct operation on a non-unique index.\n\n";

    // Load data
    auto keys    = read_bin(keys_file);
    auto point_q = read_bin(point_file);
    auto range_q = read_range_bin(range_file);

    std::sort(keys.begin(), keys.end());

    // Distinct key stats
    {
        int64_t prev = std::numeric_limits<int64_t>::min();
        int n_distinct = 0;
        int max_count  = 0;
        int cur_count  = 0;
        for (int64_t k : keys) {
            if (k != prev) { n_distinct++; max_count = std::max(max_count, cur_count); cur_count = 1; prev = k; }
            else ++cur_count;
        }
        max_count = std::max(max_count, cur_count);
        double dup_pct = (1.0 - static_cast<double>(n_distinct) / keys.size()) * 100.0;
        std::cout << "Dataset stats:\n"
                  << "  total keys    : " << keys.size()   << "\n"
                  << "  distinct keys : " << n_distinct     << "\n"
                  << "  duplication % : " << dup_pct        << "\n"
                  << "  hottest key   : " << max_count      << " copies\n\n";
    }

    // Run benchmarks
    std::cout << "[1/2] Standard RMI (trained on all 1M keys)...\n";
    auto std_r = bench_rmi_standard(keys, point_q, range_q);
    print_result(std_r);

    std::cout << "[2/2] RMI_Dedup (trained on distinct keys + count array)...\n";
    auto ded_r = bench_rmi_dedup(keys, point_q, range_q);
    print_result(ded_r);

    // Summary comparison
    double point_speedup = std_r.point_median_ns / ded_r.point_median_ns;
    double range_speedup = std_r.range_median_ns / ded_r.range_median_ns;
    double mem_reduction = static_cast<double>(std_r.memory_kb) / ded_r.memory_kb;
    int    err_reduction = std_r.max_error - ded_r.max_error;

    std::cout << "=== Summary ===\n"
              << "  max_error:      " << std_r.max_error << " → " << ded_r.max_error
              << "  (reduction: "     << err_reduction << " positions)\n"
              << "  point query:    " << std_r.point_median_ns << " ns → "
              << ded_r.point_median_ns << " ns  (" << point_speedup << "× faster)\n"
              << "  range query:    " << std_r.range_median_ns << " ns → "
              << ded_r.range_median_ns << " ns  (" << range_speedup << "× faster)\n"
              << "  memory:         " << std_r.memory_kb << " KB → "
              << ded_r.memory_kb << " KB  (" << mem_reduction << "× smaller)\n\n";

    // Write CSV
    const std::string out_path = RESULTS_DIR + "/benchmark_dedup_results.csv";
    std::ofstream csv(out_path);
    csv << "structure,build_ms,n_keys_stored,max_error,"
           "point_median_ns,point_p99_ns,range_median_ns,range_p99_ns,memory_kb\n";
    for (const auto& r : {std_r, ded_r}) {
        csv << r.structure     << ","
            << r.build_ms      << ","
            << r.n_keys_stored << ","
            << r.max_error     << ","
            << r.point_median_ns << ","
            << r.point_p99_ns    << ","
            << r.range_median_ns << ","
            << r.range_p99_ns    << ","
            << r.memory_kb     << "\n";
    }
    std::cout << "Results written to " << out_path << "\n";
    return 0;
}

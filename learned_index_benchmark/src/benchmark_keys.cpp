// benchmark_keys.cpp
//
// Benchmarks two key-distribution scenarios that directly address the thesis's
// theoretical claims about how key characteristics affect index performance:
//
// ── Scenario 1: DUPLICATE KEYS (duplicate_1M) ────────────────────────────────
//   1M lognormal keys quantized to the nearest 20 (~90% duplication rate).
//   Duplicates are KEPT — both structures store all 1M entries. ~96K distinct
//   values exist; the average key appears ~10.4 times, the hottest 41 times.
//
//   Point queries use count_key() — "find ALL records with this key" — the
//   realistic operation on a non-unique index.
//
//   Expected findings:
//     B+Tree  — cost scales with the duplicate count of the queried key:
//               a hot key with 500 copies requires scanning 500 leaf entries.
//     RMI     — duplicates inflate max_error because the same key occupies many
//               consecutive positions; the binary-search correction window widens
//               proportionally, increasing query latency for hot keys.
//
// ── Scenario 2: COMPOSITE KEYS (composite_1M) ────────────────────────────────
//   1M keys with 300 groups of non-uniform sizes (power-law: largest group
//   ~50K keys, smallest ~300 keys), mirroring real structures like
//   (category_id, product_id).  key = group_offset + suffix.
//   The non-uniform sizes break any accidental leaf/group alignment.
//
//   Range queries are prefix-scans: retrieve all keys for a random group.
//   Group sizes vary, so range query cost varies realistically.
//
//   Expected findings:
//     B+Tree  — inter-cluster gaps are irrelevant; prefix-range scans walk the
//               leaf chain, cost proportional to group size.
//     RMI     — non-uniform group sizes mean some leaf models cover regions with
//               large inter-cluster gaps, inflating max_error vs uniform data.
//
// Output: results/benchmark_keys_results.csv
//   Columns: dataset, structure, build_ms, point_median_ns, point_p99_ns,
//            range_median_ns, range_p99_ns, memory_kb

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

// ── Statistics ────────────────────────────────────────────────────────────────

static double median(std::vector<double> v) {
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

static double mean_of(const std::vector<double>& v) {
    double s = 0; for (double x : v) s += x; return s / v.size();
}

// ── I/O ───────────────────────────────────────────────────────────────────────

static std::vector<int64_t> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "ERROR: cannot open " << path << "\n"; std::exit(1); }
    auto bytes = (size_t)f.tellg(); f.seekg(0);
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

// ── Cache flush & CPU warm-up ─────────────────────────────────────────────────

static void flush_cache() {
    static constexpr size_t FLUSH_BYTES = 64ULL * 1024 * 1024;
    static std::vector<char> buf(FLUSH_BYTES, 1);
    volatile char sink = 0;
    for (size_t i = 0; i < FLUSH_BYTES; i += 64) sink ^= buf[i];
    (void)sink;
}

static void cpu_warmup() {
    volatile uint64_t x = 1;
    auto deadline = Clock::now() + std::chrono::milliseconds(500);
    while (Clock::now() < deadline)
        for (int i = 0; i < 10000; ++i) x = x * 6364136223846793005ULL + 1;
    (void)x;
}

// ── Result ────────────────────────────────────────────────────────────────────

struct KeysResult {
    std::string dataset;
    std::string structure;
    double      build_ms;
    double      point_median_ns;
    double      point_p99_ns;
    double      range_median_ns;
    double      range_p99_ns;
    size_t      memory_kb;
    // kept for terminal output only
    int         rmi_max_error;
    double      point_mean_ns;
    double      range_mean_ns;
};

static constexpr int N_TRIALS      = 15;
static constexpr int BATCH_REPEATS = 3;

template<typename QueryFn>
static std::vector<double> time_batch(size_t batch_size, QueryFn fn) {
    fn();
    std::vector<double> per_op_ns(N_TRIALS);
    for (int t = 0; t < N_TRIALS; ++t) {
        int64_t t0 = now_ns();
        for (int r = 0; r < BATCH_REPEATS; ++r) fn();
        int64_t t1 = now_ns();
        per_op_ns[t] = (double)(t1 - t0) / ((double)batch_size * BATCH_REPEATS);
    }
    return per_op_ns;
}

static int choose_num_leaves(size_t n) {
    int nl = (int)std::sqrt((double)n);
    return std::max(100, std::min(10000, (nl / 100) * 100));
}

// ── B+Tree bench ──────────────────────────────────────────────────────────────

static KeysResult bench_bptree(
    const std::string&                          name,
    const std::vector<int64_t>&                 keys,
    const std::vector<int64_t>&                 point_q,
    const std::vector<std::pair<int64_t,int64_t>>& range_q,
    bool use_count_key = false)
{
    KeysResult r{};
    r.dataset       = name;
    r.structure     = "BPTree";
    r.rmi_max_error = -1;

    int64_t t0 = now_ns();
    bpt::BPTree tree;
    for (int64_t k : keys) tree.insert(k);
    r.build_ms   = (double)(now_ns() - t0) / 1e6;
    r.memory_kb  = tree.memory_bytes() / 1024;

    {
        volatile int sink = 0;
        flush_cache();
        std::function<void()> fn;
        if (use_count_key)
            fn = [&]() { for (int64_t q : point_q) sink += tree.count_key(q); };
        else
            fn = [&]() { for (int64_t q : point_q) sink += tree.find(q) ? 1 : 0; };
        auto trials = time_batch(point_q.size(), fn);
        (void)sink;
        r.point_mean_ns   = mean_of(trials);
        r.point_median_ns = median(trials);
        r.point_p99_ns    = percentile(trials, 99);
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
    }

    return r;
}

// ── RMI bench ─────────────────────────────────────────────────────────────────

static KeysResult bench_rmi(
    const std::string&                          name,
    const std::vector<int64_t>&                 keys,
    const std::vector<int64_t>&                 point_q,
    const std::vector<std::pair<int64_t,int64_t>>& range_q,
    int num_leaves,
    bool use_count_key = false)
{
    KeysResult r{};
    r.dataset    = name;
    r.structure  = "RMI";

    int64_t t0 = now_ns();
    rmi::RMI idx;
    idx.build(keys, num_leaves);
    r.build_ms      = (double)(now_ns() - t0) / 1e6;
    r.rmi_max_error = idx.max_error();
    r.memory_kb     = (size_t)idx.model_bytes() / 1024;

    {
        volatile int sink = 0;
        flush_cache();
        std::function<void()> fn;
        if (use_count_key)
            fn = [&]() { for (int64_t q : point_q) sink += idx.count_key(q); };
        else
            fn = [&]() { for (int64_t q : point_q) sink += idx.find(q) ? 1 : 0; };
        auto trials = time_batch(point_q.size(), fn);
        (void)sink;
        r.point_mean_ns   = mean_of(trials);
        r.point_median_ns = median(trials);
        r.point_p99_ns    = percentile(trials, 99);
    }

    {
        volatile int sink = 0;
        flush_cache();
        auto fn     = [&]() {
            for (auto& qr : range_q) sink += idx.range_count(qr.first, qr.second);
        };
        auto trials = time_batch(range_q.size(), fn);
        (void)sink;
        r.range_mean_ns   = mean_of(trials);
        r.range_median_ns = median(trials);
        r.range_p99_ns    = percentile(trials, 99);
    }

    return r;
}

// ── CSV writer ────────────────────────────────────────────────────────────────

static void write_csv(const std::vector<KeysResult>& results, const std::string& path) {
    std::ofstream f(path);
    f << "dataset,structure,build_ms,"
         "point_median_ns,point_p99_ns,"
         "range_median_ns,range_p99_ns,"
         "memory_kb\n";
    for (auto& r : results) {
        f << r.dataset          << ","
          << r.structure        << ","
          << r.build_ms         << ","
          << r.point_median_ns  << ","
          << r.point_p99_ns     << ","
          << r.range_median_ns  << ","
          << r.range_p99_ns     << ","
          << r.memory_kb        << "\n";
    }
    std::cout << "Results written to " << path << "\n";
}

// ── main ──────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    pin_to_core();

    std::string data_dir = "data";
    if (argc > 1) data_dir = argv[1];

    std::filesystem::create_directories("results");

    std::cout << "CPU warm-up (500 ms)...\n";
    cpu_warmup();

    std::cout << "Key-distribution benchmark\n"
              << "  Methodology: batch-timed (" << BATCH_REPEATS << " repeats/trial), "
              << "cache-flushed between structures, median of " << N_TRIALS << " trials\n\n";

    std::vector<KeysResult> all_results;

    // ── Scenario 1: Duplicate keys ────────────────────────────────────────────

    {
        std::string keys_file  = data_dir + "/duplicate_1M.bin";
        std::string point_file = data_dir + "/point_queries_duplicate_20K.bin";
        std::string range_file = data_dir + "/range_queries_duplicate_2K.bin";

        if (!std::filesystem::exists(keys_file)) {
            std::cout << "Skipping duplicate_1M (file not found — run generate_keys_datasets.py first)\n\n";
        } else {
            std::cout << "=== Scenario 1: duplicate_1M ===\n";
            std::cout << "  1M lognormal keys quantized to nearest 20 (~90% duplication) — duplicates kept\n";
            std::cout << "  Point query = count_key() (find ALL records matching key)\n";

            auto keys = read_bin(keys_file);
            std::sort(keys.begin(), keys.end());
            std::cout << "  Entries: " << keys.size() << "\n";

            auto point_q = read_bin(point_file);
            auto range_q = read_range_bin(range_file);

            int nl = choose_num_leaves(keys.size());
            std::cout << "  Queries: " << point_q.size() << " point (count_key), "
                      << range_q.size() << " range  |  RMI leaves: " << nl << "\n";

            std::cout << "  [1/2] B+ Tree..."; std::cout.flush();
            auto rb = bench_bptree("duplicate_1M", keys, point_q, range_q, true);
            printf(" done\n"
                   "        build=%.1f ms | mem=%zu KB\n"
                   "        point  mean=%.1f  median=%.1f  p99=%.1f ns\n"
                   "        range  mean=%.1f  median=%.1f  p99=%.1f ns\n",
                   rb.build_ms, rb.memory_kb,
                   rb.point_mean_ns, rb.point_median_ns, rb.point_p99_ns,
                   rb.range_mean_ns, rb.range_median_ns, rb.range_p99_ns);
            all_results.push_back(rb);

            std::cout << "  [2/2] RMI...    "; std::cout.flush();
            auto rr = bench_rmi("duplicate_1M", keys, point_q, range_q, nl, true);
            printf(" done\n"
                   "        build=%.1f ms | eps=%d | mem=%zu KB\n"
                   "        NOTE: max_error inflated by duplicate positions in sorted array\n"
                   "        point  mean=%.1f  median=%.1f  p99=%.1f ns\n"
                   "        range  mean=%.1f  median=%.1f  p99=%.1f ns\n\n",
                   rr.build_ms, rr.rmi_max_error, rr.memory_kb,
                   rr.point_mean_ns, rr.point_median_ns, rr.point_p99_ns,
                   rr.range_mean_ns, rr.range_median_ns, rr.range_p99_ns);
            all_results.push_back(rr);
        }
    }

    // ── Scenario 2: Composite keys ────────────────────────────────────────────

    {
        std::string keys_file  = data_dir + "/composite_1M.bin";
        std::string point_file = data_dir + "/point_queries_composite_100K.bin";
        std::string range_file = data_dir + "/range_queries_composite_10K.bin";

        if (!std::filesystem::exists(keys_file)) {
            std::cout << "Skipping composite_1M (file not found — run generate_keys_datasets.py first)\n\n";
        } else {
            std::cout << "=== Scenario 2: composite_1M ===\n";
            std::cout << "  300 groups, power-law sizes (largest ~50K, smallest ~300 keys)\n";
            std::cout << "  Range queries = prefix-scans (variable size per group)\n";

            auto keys = read_bin(keys_file);
            std::sort(keys.begin(), keys.end());
            std::cout << "  Keys: " << keys.size() << "\n";

            auto point_q = read_bin(point_file);
            auto range_q = read_range_bin(range_file);

            int nl = choose_num_leaves(keys.size());
            std::cout << "  Queries: " << point_q.size() << " point, "
                      << range_q.size() << " prefix-range  |  RMI leaves: " << nl << "\n";

            std::cout << "  [1/2] B+ Tree..."; std::cout.flush();
            auto rb = bench_bptree("composite_1M", keys, point_q, range_q);
            printf(" done\n"
                   "        build=%.1f ms | mem=%zu KB\n"
                   "        point  mean=%.1f  median=%.1f  p99=%.1f ns\n"
                   "        range  mean=%.1f  median=%.1f  p99=%.1f ns\n",
                   rb.build_ms, rb.memory_kb,
                   rb.point_mean_ns, rb.point_median_ns, rb.point_p99_ns,
                   rb.range_mean_ns, rb.range_median_ns, rb.range_p99_ns);
            all_results.push_back(rb);

            std::cout << "  [2/2] RMI...    "; std::cout.flush();
            auto rr = bench_rmi("composite_1M", keys, point_q, range_q, nl);
            printf(" done\n"
                   "        build=%.1f ms | eps=%d | mem=%zu KB\n"
                   "        NOTE: non-uniform group sizes inflate max_error at group boundaries\n"
                   "        point  mean=%.1f  median=%.1f  p99=%.1f ns\n"
                   "        range  mean=%.1f  median=%.1f  p99=%.1f ns\n\n",
                   rr.build_ms, rr.rmi_max_error, rr.memory_kb,
                   rr.point_mean_ns, rr.point_median_ns, rr.point_p99_ns,
                   rr.range_mean_ns, rr.range_median_ns, rr.range_p99_ns);
            all_results.push_back(rr);
        }
    }

    write_csv(all_results, "results/benchmark_keys_results.csv");
    std::cout << "Done.\n";
    return 0;
}

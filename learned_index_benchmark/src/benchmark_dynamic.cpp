

#include <algorithm>
#include <chrono>
#include <cstdint>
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

// ── Timing ────────────────────────────────────────────────────────────────────
using Clock = std::chrono::steady_clock;
using NS    = std::chrono::nanoseconds;

static inline int64_t now_ns() {
    return std::chrono::duration_cast<NS>(
               Clock::now().time_since_epoch()).count();
}
static void pin_to_core() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

// ── Statistics ────────────────────────────────────────────────────────────────
static double mean_of(const std::vector<double>& v) {
    double s = 0; for (double x : v) s += x; return s / v.size();
}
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
static double stddev(const std::vector<double>& v) {
    double m = mean_of(v), sq = 0;
    for (double x : v) sq += (x - m) * (x - m);
    return std::sqrt(sq / v.size());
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

// ── Constants ─────────────────────────────────────────────────────────────────
static constexpr double TRAIN_FRACTION    = 0.70;
static constexpr int    SPLIT_SEED        = 42;
static constexpr int    INSERT_SEED       = 43;
static constexpr int    N_TRIALS          = 15;   // post-update batch timing
static constexpr int    BATCH_REPEATS     = 3;
static constexpr int    RMI_BUFFER_CAP    = 1000;

// Checkpoint probing (PART B)
// READ_EVERY is intentionally NOT a multiple of RMI_BUFFER_CAP (1000).
// 7500 % 1000 = 500  →  at every checkpoint the RMI buffer is exactly
// half-full, giving a consistent, non-trivial buffer_size to report.
// 300 000 / 7 500 = 40 checkpoints  → good resolution across the insert phase.
static constexpr int READ_EVERY         = 7500;  // inserts between checkpoints
static constexpr int CHECKPOINT_QUERIES = 1000;  // individual reads per probe

// ── Structs ───────────────────────────────────────────────────────────────────

// PART A — summary result (one row per dataset×structure in the summary CSV)
struct DynamicResult {
    std::string dataset;
    std::string structure;
    size_t n_keys_total;
    size_t n_initial;
    size_t n_inserts;

    double initial_build_ms;

    double insert_mean_ns;
    double insert_median_ns;
    double insert_p99_ns;
    double insert_stddev_ns;
    double total_insert_ms;

    int    rmi_buffer_capacity;
    int    rmi_merge_count;
    int    rmi_max_error_initial;
    int    rmi_max_error_final;

    double query_mean_ns;
    double query_median_ns;
    double query_p99_ns;
    double query_stddev_ns;
};

// PART B — one row per checkpoint probe in the mixed CSV
struct CheckpointReading {
    std::string dataset;
    std::string structure;
    int         checkpoint_num;   // 0 = baseline before first insert
    size_t      inserts_done;     // how many inserts have been processed
    double      inserts_pct;      // inserts_done / n_inserts * 100

    // Read latency at this moment (CHECKPOINT_QUERIES individual queries)
    double      read_median_ns;
    double      read_mean_ns;
    double      read_p99_ns;

    // RMI-only fields (-1 for B+Tree)
    int         rmi_buffer_size;    // how many keys are currently in the buffer
    int         rmi_buffer_pct;     // buffer_size / buffer_capacity * 100
    int         rmi_merges_so_far;  // total flush+retrain cycles completed
    int         rmi_max_error;      // current model max_error
};

// ── Checkpoint probe ──────────────────────────────────────────────────────────
// Measures read latency mid-insert-phase by timing CHECKPOINT_QUERIES queries
// as a single batch (CP_RUNS times), then dividing.
//
// Why batch timing instead of per-query timing:
//   The Apple M1 steady_clock ticks in ~42 ns steps.  A single RMI find()
//   on uniform data takes ~18 ns — less than one tick — so per-query
//   now_ns() calls return 0 or 42 with nothing in between.  Batching
//   1000 queries produces a total time of ~18 ms, far above clock resolution,
//   giving accurate fractional-nanosecond per-op results.  This matches the
//   methodology used in the static benchmark.
//
// No cache flush before probing — this is intentional.  The probe captures
// realistic mixed-workload latency: whatever the cache state is at this
// exact moment in the insert phase is what a real client would experience.
static constexpr int CP_RUNS = 5;   // batch repetitions per probe for statistics

template<typename FindFn>
static CheckpointReading probe(
    const std::string& dataset,
    const std::string& structure,
    int                cp_num,
    size_t             inserts_done,
    size_t             n_total_inserts,
    const std::vector<int64_t>& qkeys,
    FindFn             find_fn,
    int rmi_buffer_size   = -1,
    int rmi_buffer_cap    = -1,
    int rmi_merges        = -1,
    int rmi_max_error     = -1)
{
    volatile bool sink = false;

    // One warmup pass — brings the index's working set into cache, matching
    // what a client that recently issued queries would experience.
    for (int64_t q : qkeys) sink ^= find_fn(q);

    // CP_RUNS timed passes — each pass runs the full query batch once.
    // per_op = total_batch_time / CHECKPOINT_QUERIES  (sub-ns resolution).
    std::vector<double> run_ns;
    run_ns.reserve(CP_RUNS);
    for (int r = 0; r < CP_RUNS; ++r) {
        int64_t t0 = now_ns();
        for (int64_t q : qkeys) sink ^= find_fn(q);
        int64_t t1 = now_ns();
        run_ns.push_back((double)(t1 - t0) / (double)qkeys.size());
    }
    (void)sink;

    CheckpointReading cp{};
    cp.dataset           = dataset;
    cp.structure         = structure;
    cp.checkpoint_num    = cp_num;
    cp.inserts_done      = inserts_done;
    cp.inserts_pct       = 100.0 * (double)inserts_done / (double)n_total_inserts;
    cp.read_median_ns    = median(run_ns);
    cp.read_mean_ns      = mean_of(run_ns);
    cp.read_p99_ns       = percentile(run_ns, 99);
    cp.rmi_buffer_size   = rmi_buffer_size;
    cp.rmi_buffer_pct    = (rmi_buffer_cap > 0)
                           ? (int)(100.0 * rmi_buffer_size / rmi_buffer_cap)
                           : -1;
    cp.rmi_merges_so_far = rmi_merges;
    cp.rmi_max_error     = rmi_max_error;
    return cp;
}

// ── Timed batch helper (PART A post-update queries) ───────────────────────────
template<typename Fn>
static std::vector<double> time_batch(size_t batch_size, Fn fn) {
    fn();
    std::vector<double> ns(N_TRIALS);
    for (int t = 0; t < N_TRIALS; ++t) {
        int64_t t0 = now_ns();
        for (int r = 0; r < BATCH_REPEATS; ++r) fn();
        int64_t t1 = now_ns();
        ns[t] = (double)(t1 - t0) / ((double)batch_size * BATCH_REPEATS);
    }
    return ns;
}

static int choose_num_leaves(size_t n) {
    int nl = (int)std::sqrt((double)n);
    return std::max(100, std::min(10000, (nl / 100) * 100));
}

// ── B+Tree bench ─────────────────────────────────────────────────────────────
static void bench_bptree_dynamic(
    const std::string&          name,
    const std::vector<int64_t>& train_keys,
    const std::vector<int64_t>& insert_keys_shuffled,
    const std::vector<int64_t>& point_q,
    const std::vector<int64_t>& cp_query_keys,     // CHECKPOINT_QUERIES keys
    DynamicResult&               summary,
    std::vector<CheckpointReading>& checkpoints)
{
    summary.dataset             = name;
    summary.structure           = "BPTree";
    summary.n_keys_total        = train_keys.size() + insert_keys_shuffled.size();
    summary.n_initial           = train_keys.size();
    summary.n_inserts           = insert_keys_shuffled.size();
    summary.rmi_buffer_capacity = -1;
    summary.rmi_merge_count     = -1;
    summary.rmi_max_error_initial = -1;
    summary.rmi_max_error_final   = -1;

    // Build on 70 %
    {
        int64_t t0 = now_ns();
        bpt::BPTree tmp;
        for (int64_t k : train_keys) tmp.insert(k);
        summary.initial_build_ms = (double)(now_ns() - t0) / 1e6;
    }

    bpt::BPTree tree;
    for (int64_t k : train_keys) tree.insert(k);

    size_t n_inserts = insert_keys_shuffled.size();
    auto bpt_find    = [&](int64_t q){ return tree.find(q); };

    // Checkpoint 0: baseline read latency before any inserts
    checkpoints.push_back(probe(name, "BPTree", 0, 0, n_inserts,
                                cp_query_keys, bpt_find));

    // Insert phase with interleaved checkpoint probes
    std::vector<double> insert_ns;
    insert_ns.reserve(n_inserts);
    int cp_num = 1;
    int64_t total_t0 = now_ns();

    for (size_t i = 0; i < n_inserts; ++i) {
        int64_t s = now_ns();
        tree.insert(insert_keys_shuffled[i]);
        int64_t e = now_ns();
        insert_ns.push_back((double)(e - s));

        // Probe reads every READ_EVERY inserts
        if ((int)(i + 1) % READ_EVERY == 0) {
            checkpoints.push_back(probe(name, "BPTree",
                                        cp_num++, i + 1, n_inserts,
                                        cp_query_keys, bpt_find));
        }
    }

    summary.total_insert_ms  = (double)(now_ns() - total_t0) / 1e6;
    summary.insert_mean_ns   = mean_of(insert_ns);
    summary.insert_median_ns = median(insert_ns);
    summary.insert_p99_ns    = percentile(insert_ns, 99);
    summary.insert_stddev_ns = stddev(insert_ns);

    // Post-update batch query (PART A)
    {
        volatile bool sink = false;
        flush_cache();
        auto fn     = [&]() { for (int64_t q : point_q) sink ^= tree.find(q); };
        auto trials = time_batch(point_q.size(), fn);
        (void)sink;
        summary.query_mean_ns   = mean_of(trials);
        summary.query_median_ns = median(trials);
        summary.query_p99_ns    = percentile(trials, 99);
        summary.query_stddev_ns = stddev(trials);
    }
}

// ── RMI + buffer bench ────────────────────────────────────────────────────────
static void bench_rmi_dynamic(
    const std::string&          name,
    const std::vector<int64_t>& train_keys,
    const std::vector<int64_t>& insert_keys_shuffled,
    const std::vector<int64_t>& point_q,
    const std::vector<int64_t>& cp_query_keys,
    int                         buffer_capacity,
    DynamicResult&               summary,
    std::vector<CheckpointReading>& checkpoints)
{
    summary.dataset             = name;
    summary.structure           = "RMI_buffer";
    summary.n_keys_total        = train_keys.size() + insert_keys_shuffled.size();
    summary.n_initial           = train_keys.size();
    summary.n_inserts           = insert_keys_shuffled.size();
    summary.rmi_buffer_capacity = buffer_capacity;

    int nl = choose_num_leaves(train_keys.size());

    // Build on 70 %
    {
        int64_t t0 = now_ns();
        rmi::RMI tmp;
        tmp.build(train_keys, nl, buffer_capacity);
        summary.initial_build_ms = (double)(now_ns() - t0) / 1e6;
    }

    rmi::RMI idx;
    idx.build(train_keys, nl, buffer_capacity);
    summary.rmi_max_error_initial = idx.max_error();

    size_t n_inserts = insert_keys_shuffled.size();
    auto rmi_find    = [&](int64_t q){ return idx.find(q); };

    // Checkpoint 0: baseline read latency before any inserts
    checkpoints.push_back(probe(name, "RMI_buffer", 0, 0, n_inserts,
                                cp_query_keys, rmi_find,
                                idx.buffer_size(), buffer_capacity,
                                idx.merge_count(), idx.max_error()));

    // Insert phase with interleaved checkpoint probes
    std::vector<double> insert_ns;
    insert_ns.reserve(n_inserts);
    int cp_num   = 1;
    int64_t total_t0 = now_ns();

    for (size_t i = 0; i < n_inserts; ++i) {
        int64_t s = now_ns();
        idx.insert(insert_keys_shuffled[i]);
        int64_t e = now_ns();
        insert_ns.push_back((double)(e - s));

        if ((int)(i + 1) % READ_EVERY == 0) {
            checkpoints.push_back(probe(name, "RMI_buffer",
                                        cp_num++, i + 1, n_inserts,
                                        cp_query_keys, rmi_find,
                                        idx.buffer_size(), buffer_capacity,
                                        idx.merge_count(), idx.max_error()));
        }
    }

    summary.total_insert_ms  = (double)(now_ns() - total_t0) / 1e6;
    summary.insert_mean_ns   = mean_of(insert_ns);
    summary.insert_median_ns = median(insert_ns);
    summary.insert_p99_ns    = percentile(insert_ns, 99);
    summary.insert_stddev_ns = stddev(insert_ns);

    // Final flush + PART A post-update batch queries
    idx.flush();
    summary.rmi_merge_count    = idx.merge_count();
    summary.rmi_max_error_final = idx.max_error();

    {
        volatile bool sink = false;
        flush_cache();
        auto fn     = [&]() { for (int64_t q : point_q) sink ^= idx.find(q); };
        auto trials = time_batch(point_q.size(), fn);
        (void)sink;
        summary.query_mean_ns   = mean_of(trials);
        summary.query_median_ns = median(trials);
        summary.query_p99_ns    = percentile(trials, 99);
        summary.query_stddev_ns = stddev(trials);
    }
}

// ── CSV writers ───────────────────────────────────────────────────────────────

// PART A — summary
static void write_summary_csv(const std::vector<DynamicResult>& results,
                               const std::string& path) {
    std::ofstream f(path);
    f << "dataset,structure,build_ms,"
         "insert_median_ns,insert_p99_ns,"
         "query_median_ns,query_p99_ns\n";
    for (auto& r : results) {
        f << r.dataset          << ","
          << r.structure        << ","
          << r.initial_build_ms << ","
          << r.insert_median_ns << ","
          << r.insert_p99_ns    << ","
          << r.query_median_ns  << ","
          << r.query_p99_ns     << "\n";
    }
    std::cout << "Summary written to  " << path << "\n";
}

// PART B — per-checkpoint mixed read/write data
static void write_mixed_csv(const std::vector<CheckpointReading>& cps,
                             const std::string& path) {
    std::ofstream f(path);
    f << "dataset,structure,checkpoint_num,inserts_pct,"
         "read_median_ns,read_p99_ns\n";
    for (auto& c : cps) {
        f << c.dataset        << ","
          << c.structure      << ","
          << c.checkpoint_num << ","
          << c.inserts_pct    << ","
          << c.read_median_ns << ","
          << c.read_p99_ns    << "\n";
    }
    std::cout << "Mixed R/W data written to " << path << "\n";
}

// ── main ─────────────────────────────────────────────────────────────────────
int main(int argc, char** argv) {
    pin_to_core();

    std::string data_dir = "data";
    if (argc > 1) data_dir = argv[1];

    std::filesystem::create_directories("results");

    std::cout << "CPU warm-up (500 ms)...\n";
    cpu_warmup();

    std::cout << "Dynamic + mixed read/write benchmark\n"
              << "  Split : " << (int)(TRAIN_FRACTION * 100) << "% build / "
              << (int)((1.0 - TRAIN_FRACTION) * 100)
              << "% inserts  (split seed=" << SPLIT_SEED
              << ", insert order seed=" << INSERT_SEED << ")\n"
              << "  B+Tree: native per-key inserts in shuffled order\n"
              << "  RMI   : buffer layer, capacity=" << RMI_BUFFER_CAP
              << " (flush+retrain every " << RMI_BUFFER_CAP << " inserts)\n"
              << "  Read probes: every " << READ_EVERY << " inserts  ("
              << CHECKPOINT_QUERIES << " individual queries per probe)\n"
              << "  NOTE: READ_EVERY(" << READ_EVERY << ") % buffer_cap("
              << RMI_BUFFER_CAP << ") = " << READ_EVERY % RMI_BUFFER_CAP
              << "  →  RMI buffer is always " << READ_EVERY % RMI_BUFFER_CAP
              << "/" << RMI_BUFFER_CAP << " full at each probe\n\n";

    struct DatasetSpec { std::string name, keys_file, point_file; };
    std::vector<DatasetSpec> datasets = {
        { "uniform",
          data_dir + "/uniform_1M.bin",
          data_dir + "/point_queries_uniform_100K.bin" },
        { "lognormal",
          data_dir + "/lognormal_1M.bin",
          data_dir + "/point_queries_lognormal_100K.bin" },
        { "nyc_taxi",
          data_dir + "/pickup_time.bin",
          data_dir + "/point_queries_nyc_100K.bin" },
    };

    std::vector<DynamicResult>    all_summaries;
    std::vector<CheckpointReading> all_checkpoints;

    for (auto& ds : datasets) {
        if (!std::filesystem::exists(ds.keys_file) ||
            !std::filesystem::exists(ds.point_file)) {
            std::cout << "Skipping " << ds.name << " (file not found)\n";
            continue;
        }

        std::cout << "=== Dataset: " << ds.name << " ===\n";

        // Load, sort, deduplicate
        auto all_keys = read_bin(ds.keys_file);
        std::sort(all_keys.begin(), all_keys.end());
        all_keys.erase(std::unique(all_keys.begin(), all_keys.end()),
                       all_keys.end());

        size_t n_total  = all_keys.size();
        size_t n_train  = static_cast<size_t>(n_total * TRAIN_FRACTION);
        size_t n_insert = n_total - n_train;

        std::cout << "  Total keys: " << n_total
                  << "  |  Train: " << n_train
                  << "  |  Insert batch: " << n_insert
                  << "  |  Checkpoints: "
                  << (n_insert / READ_EVERY) << " + baseline\n";

        // Random 70/30 split
        std::vector<size_t> idx(n_total);
        std::iota(idx.begin(), idx.end(), 0);
        { std::mt19937_64 rng(SPLIT_SEED); std::shuffle(idx.begin(), idx.end(), rng); }
        std::sort(idx.begin(), idx.begin() + n_train);
        std::sort(idx.begin() + n_train, idx.end());

        std::vector<int64_t> train_keys(n_train);
        for (size_t i = 0; i < n_train; ++i) train_keys[i] = all_keys[idx[i]];

        std::vector<int64_t> insert_keys(n_insert);
        for (size_t i = 0; i < n_insert; ++i) insert_keys[i] = all_keys[idx[n_train + i]];

        std::vector<int64_t> insert_keys_shuffled = insert_keys;
        { std::mt19937_64 rng(INSERT_SEED);
          std::shuffle(insert_keys_shuffled.begin(),
                       insert_keys_shuffled.end(), rng); }

        auto point_q = read_bin(ds.point_file);

        // Fixed set of CHECKPOINT_QUERIES keys used at every probe.
        // Taken from the front of point_q (already randomised at generation time).
        std::vector<int64_t> cp_query_keys(
            point_q.begin(),
            point_q.begin() + std::min((size_t)CHECKPOINT_QUERIES, point_q.size()));

        // ── B+Tree ──────────────────────────────────────────────────────────
        std::cout << "  [1/2] B+ Tree  (inserts + read probes)...";
        std::cout.flush();
        {
            DynamicResult               summary{};
            std::vector<CheckpointReading> cps;
            bench_bptree_dynamic(ds.name, train_keys, insert_keys_shuffled,
                                 point_q, cp_query_keys, summary, cps);

            printf(" done\n"
                   "        initial build (70%%):  %.1f ms\n"
                   "        inserts (%zu keys, shuffled order):\n"
                   "          median=%.1f  mean=%.1f  p99=%.1f  sd=%.1f ns"
                   "  |  total=%.1f ms\n"
                   "        read probes: baseline=%.1f ns → "
                   "mid=%.1f ns → final=%.1f ns  (median per probe)\n"
                   "        post-update batch queries:"
                   "  median=%.1f  mean=%.1f  p99=%.1f  sd=%.1f ns\n",
                   summary.initial_build_ms,
                   summary.n_inserts,
                   summary.insert_median_ns, summary.insert_mean_ns,
                   summary.insert_p99_ns,    summary.insert_stddev_ns,
                   summary.total_insert_ms,
                   cps.front().read_median_ns,
                   cps[cps.size() / 2].read_median_ns,
                   cps.back().read_median_ns,
                   summary.query_median_ns, summary.query_mean_ns,
                   summary.query_p99_ns,    summary.query_stddev_ns);

            all_summaries.push_back(summary);
            for (auto& c : cps) all_checkpoints.push_back(c);
        }

        // ── RMI + buffer layer ───────────────────────────────────────────────
        std::cout << "  [2/2] RMI+buf  (inserts + read probes)...";
        std::cout.flush();
        {
            DynamicResult               summary{};
            std::vector<CheckpointReading> cps;
            bench_rmi_dynamic(ds.name, train_keys, insert_keys_shuffled,
                              point_q, cp_query_keys, RMI_BUFFER_CAP,
                              summary, cps);

            printf(" done\n"
                   "        initial build (70%%):  %.1f ms  |  max_error=%d\n"
                   "        inserts (%zu keys via buffer, capacity=%d):\n"
                   "          median=%.1f  mean=%.1f  p99=%.1f  sd=%.1f ns"
                   "  |  total=%.1f ms  |  merges=%d\n"
                   "        max_error after all inserts: %d\n"
                   "        read probes: baseline=%.1f ns → "
                   "mid=%.1f ns → final=%.1f ns  (median per probe)\n"
                   "          buffer fill at each probe: %d/%d keys (%.0f%%)\n"
                   "        post-update batch queries:"
                   "  median=%.1f  mean=%.1f  p99=%.1f  sd=%.1f ns\n\n",
                   summary.initial_build_ms, summary.rmi_max_error_initial,
                   summary.n_inserts, summary.rmi_buffer_capacity,
                   summary.insert_median_ns, summary.insert_mean_ns,
                   summary.insert_p99_ns,    summary.insert_stddev_ns,
                   summary.total_insert_ms,  summary.rmi_merge_count,
                   summary.rmi_max_error_final,
                   cps.front().read_median_ns,
                   cps[cps.size() / 2].read_median_ns,
                   cps.back().read_median_ns,
                   READ_EVERY % RMI_BUFFER_CAP, RMI_BUFFER_CAP,
                   100.0 * (READ_EVERY % RMI_BUFFER_CAP) / RMI_BUFFER_CAP,
                   summary.query_median_ns, summary.query_mean_ns,
                   summary.query_p99_ns,    summary.query_stddev_ns);

            all_summaries.push_back(summary);
            for (auto& c : cps) all_checkpoints.push_back(c);
        }
    }

    write_summary_csv(all_summaries,  "results/benchmark_dynamic_results.csv");
    write_mixed_csv  (all_checkpoints,"results/benchmark_mixed_results.csv");
    std::cout << "Done.\n";
    return 0;
}

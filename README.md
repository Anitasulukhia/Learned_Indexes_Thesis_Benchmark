# Learned Index Benchmarks

Benchmark code for a thesis comparing **Recursive Model Index (RMI)** learned indexes against a traditional **B+ tree** across four experimental scenarios: static lookups, duplicate keys, composite keys, and dynamic inserts.

## Project Structure

```
Thesis_code/
├── learned_index_benchmark/
│   ├── include/
│   │   ├── rmi.hpp            # Two-level RMI with insert buffer
│   │   ├── rmi_dedup.hpp      # Duplicate-aware RMI with prefix-sum counts
│   │   └── bptree.hpp         # B+ tree (order-64)
│   ├── src/
│   │   ├── benchmark.cpp      # Static benchmark (uniform, lognormal, NYC taxi)
│   │   ├── benchmark_dedup.cpp  # Deduplication benchmark
│   │   ├── benchmark_dynamic.cpp # Dynamic insert benchmark
│   │   └── benchmark_keys.cpp   # Key-distribution benchmark (duplicate + composite)
│   ├── data/                  # Binary key and query files (generated)
│   ├── results/               # CSV output from benchmarks
│   └── CMakeLists.txt
├── synthetic_data/
│   ├── generate_data.py           # Uniform + lognormal datasets
│   └── generate_keys_datasets.py  # Duplicate + composite datasets
├── real_life_data/
│   ├── conversion.py              # NYC Taxi CSV → binary timestamps
│   └── generate_nyc_queries.py    # NYC query workload generator
└── plots/                         # Distribution histograms and CDFs
```

## Requirements

**C++ benchmarks**
- CMake ≥ 3.15
- C++17 compiler (clang++ or g++)

**Python data generation**
- Python ≥ 3.9
- `numpy`, `scipy`, `matplotlib`, `pandas`

Install Python dependencies:
```bash
pip install numpy scipy matplotlib pandas
```

## Building

```bash
cd learned_index_benchmark
mkdir build && cd build
cmake ..
make
```

This produces four executables in `build/`:
- `benchmark`
- `benchmark_dedup`
- `benchmark_dynamic`
- `benchmark_keys`

## Generating Data

Run these scripts before the benchmarks. From `Thesis_code/`:

```bash
# Synthetic datasets (uniform, lognormal)
python synthetic_data/generate_data.py

# Duplicate and composite datasets
python synthetic_data/generate_keys_datasets.py

# NYC Taxi dataset (requires the CSV in real_life_data/)
python real_life_data/conversion.py
python real_life_data/generate_nyc_queries.py
```

## Running Benchmarks

From `learned_index_benchmark/build/`:

```bash
# Static point + range benchmark
./benchmark

# Deduplication benchmark (RMI vs RMI_Dedup on duplicate keys)
./benchmark_dedup

# Dynamic insert benchmark (70/30 train/insert split, read probes)
./benchmark_dynamic

# Key-distribution benchmark (duplicate + composite key scenarios)
./benchmark_keys
```

Results are written as CSV files to `learned_index_benchmark/results/`.

## Datasets

| Dataset | Keys | Description |
|---|---|---|
| `uniform_1M.bin` | 1M | Uniform random, no duplicates |
| `lognormal_1M.bin` | 1M | Log-normal distribution (μ=13.5, σ=0.75) |
| `pickup_time.bin` | ~3M | NYC Yellow Taxi pickup timestamps (real-world) |
| `duplicate_1M.bin` | 1M | Lognormal quantized to nearest 20 (~90% duplicates) |
| `composite_1M.bin` | 1M | 300 groups, power-law sizes (composite key structure) |

## License

MIT — see [LICENSE](LICENSE).

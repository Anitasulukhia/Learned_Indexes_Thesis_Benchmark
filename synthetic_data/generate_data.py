"""
Creates:
1. Uniform dataset (1M keys)
2. Log-normal skewed dataset (1M keys)

Also generates:
Each for different datasets
• point queries (100K)
• range queries (10K)

"""

import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.stats import lognorm
import json


SEED = 42

N_KEYS = 1_000_000
KEY_MIN = 0
KEY_MAX = 2_000_000

POINT_QUERIES = 100_000
RANGE_QUERIES = 10_000

LOGNORMAL_SIGMA = 1.0

DATA_DIR = "synthetic_data"
PLOT_DIR = "../plots"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)

# UNIFORM DATASET

print("Generating uniform dataset...")

uniform_keys = rng.choice(KEY_MAX + 1, size=N_KEYS, replace=False)
uniform_keys.sort()

assert len(uniform_keys) == N_KEYS
assert np.all(np.diff(uniform_keys) > 0)

uniform_keys.astype(np.int64).tofile(f"{DATA_DIR}/uniform_1M.bin")

print("Uniform dataset saved")

# LOGNORMAL DATASET

print("Generating lognormal dataset...")

# mu_log shifts the peak, sigma_log controls the width of the hump
mu_log = 13.5
sigma_log = 0.75

# 1. Generate more samples than needed to account for duplicates after rounding
oversample_factor = 2.0
u = rng.uniform(0, 1, size=int(N_KEYS * oversample_factor))

# 2. Transform uniform noise into log-normal distribution
samples = lognorm.ppf(u, s=sigma_log, scale=np.exp(mu_log))

# 3. Clean the synthetic_data: Round to integers, keep unique, stay in bounds
keys = np.unique(np.round(samples).astype(np.int64))
keys = keys[(keys >= KEY_MIN) & (keys <= KEY_MAX)]

# 4. Check if we have enough. if not decrease sigma or increase oversample
if len(keys) < N_KEYS:
    raise ValueError(f"Could only find {len(keys)} unique keys. Decrease SIGMA or check range.")

# 5. Finalize: Shuffle to pick a random subset, then sort
rng.shuffle(keys)
keys = keys[:N_KEYS]
keys.sort()

# Final checks
assert len(keys) == N_KEYS
assert np.all(np.diff(keys) > 0)

keys.tofile(f"{DATA_DIR}/lognormal_1M.bin")
print("Lognormal dataset saved successfully.")


def save_styled_plot(data, title_prefix, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left Plot: Distribution (Histogram)
    ax1.hist(data, bins=100, color='skyblue', edgecolor='black', alpha=0.8)
    ax1.set_title(f"Distribution of Keys ({title_prefix})")
    ax1.set_xlabel("Key Value")
    ax1.set_ylabel("Frequency")
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    # Right Plot: CDF
    cdf_y = np.arange(1, len(data) + 1) / len(data)
    ax2.plot(data, cdf_y, color='red', linewidth=2)
    ax2.set_title(f"Cumulative Distribution Function ({title_prefix})")
    ax2.set_xlabel("Key Value")
    ax2.set_ylabel("F(x)")
    ax2.grid(linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{filename}")
    plt.close()


# Use the function for both datasets
save_styled_plot(uniform_keys, "Uniform", "uniform_distribution.png")
save_styled_plot(keys, "Lognormal", "lognormal_distribution.png")

# QUERY GENERATION

print("Generating query workloads...")

# point queries from existing keys

point_queries_uniform = rng.choice(uniform_keys, size=POINT_QUERIES, replace=False)
point_queries_uniform.sort()
point_queries_uniform.tofile(f"{DATA_DIR}/point_queries_uniform_100K.bin")

point_queries_lognormal = rng.choice(keys, size=POINT_QUERIES, replace=False)
point_queries_lognormal.sort()
point_queries_lognormal.tofile(f"{DATA_DIR}/point_queries_lognormal_100K.bin")

point_queries_uniform.astype(np.int64).tofile(
    f"{DATA_DIR}/point_queries_uniform_100K.bin"
)

point_queries_lognormal.astype(np.int64).tofile(
    f"{DATA_DIR}/point_queries_lognormal_100K.bin"
)
# range queries
# Uniform
range_width_uniform = int((uniform_keys[-1] - uniform_keys[0]) * 0.01)
lo = rng.integers(uniform_keys[0], uniform_keys[-1] - range_width_uniform, size=RANGE_QUERIES)
hi = lo + range_width_uniform
np.stack([lo, hi], axis=1).astype(np.int64).tofile(f"{DATA_DIR}/range_queries_uniform_10K.bin")

# Lognormal
range_width_lognormal = int((keys[-1] - keys[0]) * 0.01)
lo = rng.integers(keys[0], keys[-1] - range_width_lognormal, size=RANGE_QUERIES)
hi = lo + range_width_lognormal
np.stack([lo, hi], axis=1).astype(np.int64).tofile(f"{DATA_DIR}/range_queries_lognormal_10K.bin")


print("Query workloads saved")

# METADATA & STATISTICS

def get_stats(data, name):
    gaps = np.diff(data)
    stats = {
        "dataset": name,
        "count": int(len(data)),
        "min": int(np.min(data)),
        "max": int(np.max(data)),
        "mean": float(np.mean(data)),
        "std_dev": float(np.std(data)),
        "avg_gap": float(np.mean(gaps)),
        "max_gap": int(np.max(gaps)),
        "min_gap": int(np.min(gaps))
    }
    return stats

print("\n--- Dataset Statistics ---")
uniform_stats = get_stats(uniform_keys, "Uniform")
lognormal_stats = get_stats(keys, "Lognormal")

for s in [uniform_stats, lognormal_stats]:
    print(f"\n{s['dataset']} Dataset:")
    print(f"  Range:   [{s['min']}, {s['max']}]")
    print(f"  Mean:    {s['mean']:.2f}")
    print(f"  Avg Gap: {s['avg_gap']:.4f}")
    print(f"  Max Gap: {s['max_gap']}")

metadata = {"uniform": uniform_stats, "lognormal": lognormal_stats}
with open(f"{DATA_DIR}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print(f"\nMetadata saved to {DATA_DIR}/metadata.json")

# SANITY CHECKS

print("Running sanity checks...")

u = np.fromfile(f"{DATA_DIR}/uniform_1M.bin", dtype=np.int64)
l = np.fromfile(f"{DATA_DIR}/lognormal_1M.bin", dtype=np.int64)

assert len(u) == N_KEYS
assert len(l) == N_KEYS

assert np.all(np.diff(u) > 0)
assert np.all(np.diff(l) > 0)

print("All checks passed")

print("\nDataset generation complete.")
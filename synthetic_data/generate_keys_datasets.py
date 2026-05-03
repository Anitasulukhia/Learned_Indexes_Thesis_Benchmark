"""
Generates two datasets for the duplicate/composite key benchmarks:

1. duplicate_1M — 1M keys WITH duplicates kept (~90% duplication rate).
   Source: 1M lognormal samples quantized to the nearest 20 (simulating e.g.
   sensor readings rounded to 2 significant figures, or prices in cents).
   ~96K distinct values remain; hot values appear ~10 times on average,
   tail values once or twice.  Full 1M entries stored sorted — duplicates kept.

2. composite_1M — 1M composite keys with non-uniform group sizes (power law).
   key = group_offset[g] + suffix,  g ∈ [0, 299], suffix ∈ [0, group_size[g]).
   Group sizes follow a power law (largest ~75K, smallest ~1K), mirroring
   real structures like (category_id, product_id).

Both datasets get histogram + CDF plots matching the style of generate_data.py.
Output goes to ../learned_index_benchmark/data/ and ../plots/.
"""

import numpy as np
from scipy.stats import lognorm
import matplotlib.pyplot as plt
import os

SEED       = 99
DATA_DIR   = os.path.join(os.path.dirname(__file__), "../learned_index_benchmark/data")
PLOT_DIR   = os.path.join(os.path.dirname(__file__), "../plots")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)

N          = 1_000_000
MU_LOG     = 13.5
SIGMA_LOG  = 0.75
QUANT_STEP = 20     # round to nearest 20 → ~90% duplication rate

# ── Plotting helper (same style as generate_data.py) ──────────────────────────

def save_styled_plot(data, title_prefix, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.hist(data, bins=100, color='skyblue', edgecolor='black', alpha=0.8)
    ax1.set_title(f"Distribution of Keys ({title_prefix})")
    ax1.set_xlabel("Key Value")
    ax1.set_ylabel("Frequency")
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    cdf_y = np.arange(1, len(data) + 1) / len(data)
    ax2.plot(data, cdf_y, color='red', linewidth=2)
    ax2.set_title(f"Cumulative Distribution Function ({title_prefix})")
    ax2.set_xlabel("Key Value")
    ax2.set_ylabel("F(x)")
    ax2.grid(linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, filename))
    plt.close()
    print(f"  Plot saved → plots/{filename}")

# ── Dataset 1: Duplicate-kept lognormal (1M entries, ~90% duplicates) ─────────

print("Generating duplicate dataset (1M lognormal keys, quantized, duplicates kept)...")

u       = rng.uniform(0, 1, size=int(N * 1.5))
samples = lognorm.ppf(u, s=SIGMA_LOG, scale=np.exp(MU_LOG))
quant   = (np.round(samples / QUANT_STEP) * QUANT_STEP).astype(np.int64)
quant   = quant[(quant >= 0) & (quant <= 2_000_000)]

dup_keys = np.sort(quant[:N])
assert len(dup_keys) == N

dup_keys.tofile(f"{DATA_DIR}/duplicate_1M.bin")

unique_vals, counts = np.unique(dup_keys, return_counts=True)
dup_pct = (N - len(unique_vals)) / N * 100
print(f"  Total entries:   {len(dup_keys):,}  (duplicates kept)")
print(f"  Distinct values: {len(unique_vals):,}")
print(f"  Duplication rate:{dup_pct:.1f}%")
print(f"  Avg copies/key:  {len(dup_keys)/len(unique_vals):.1f}")
print(f"  Max copies/key:  {counts.max()}  (hottest value: {unique_vals[counts.argmax()]:,})")
print(f"  Keys appearing once: {(counts == 1).sum():,}")

# Point queries: uniform over distinct values (tests full cost spectrum)
n_pq = min(20_000, len(unique_vals))
pq_dup = np.sort(rng.choice(unique_vals, size=n_pq, replace=False).astype(np.int64))
pq_dup.tofile(f"{DATA_DIR}/point_queries_duplicate_20K.bin")

# Range queries: width = 1% of domain
dup_range_width = int((int(dup_keys[-1]) - int(dup_keys[0])) * 0.01)
lo = rng.integers(int(dup_keys[0]), int(dup_keys[-1]) - dup_range_width, size=2_000)
hi = lo + dup_range_width
np.stack([lo, hi], axis=1).astype(np.int64).tofile(
    f"{DATA_DIR}/range_queries_duplicate_2K.bin")
print(f"  Range width:     {dup_range_width:,}")

save_styled_plot(dup_keys, "Duplicate (lognormal, quantized)", "duplicate_distribution.png")

# ── Dataset 2: Composite keys, non-uniform group sizes (power law) ─────────────

print("\nGenerating composite-key dataset (300 groups, power-law sizes, 1M total)...")

N_GROUPS = 300
STRIDE   = 100_000

raw_sizes  = (np.arange(1, N_GROUPS + 1, dtype=float) ** -0.75)
norm_sizes = raw_sizes / raw_sizes.sum() * N
group_sizes = np.maximum(1, np.round(norm_sizes).astype(int))
diff = N - group_sizes.sum()
group_sizes[0] += diff
assert group_sizes.sum() == N

key_list = []
offsets  = []
for g in range(N_GROUPS):
    offset = g * STRIDE
    offsets.append(offset)
    key_list.append(np.arange(offset, offset + group_sizes[g], dtype=np.int64))

comp_keys = np.concatenate(key_list)
comp_keys.sort()
assert len(comp_keys) == N

comp_keys.tofile(f"{DATA_DIR}/composite_1M.bin")

print(f"  Groups: {N_GROUPS}, stride: {STRIDE:,}")
print(f"  Largest group:  {group_sizes[0]:,} keys  (group 0)")
print(f"  Smallest group: {group_sizes[-1]:,} keys  (group {N_GROUPS-1})")
print(f"  Median group:   {int(np.median(group_sizes)):,} keys")

# Point queries
pq_comp = np.sort(rng.choice(comp_keys, size=100_000, replace=False).astype(np.int64))
pq_comp.tofile(f"{DATA_DIR}/point_queries_composite_100K.bin")

# Prefix-range queries
rand_groups = rng.integers(0, N_GROUPS, size=10_000)
lo_arr = np.array([offsets[g]                      for g in rand_groups], dtype=np.int64)
hi_arr = np.array([offsets[g] + group_sizes[g] - 1 for g in rand_groups], dtype=np.int64)
np.stack([lo_arr, hi_arr], axis=1).tofile(f"{DATA_DIR}/range_queries_composite_10K.bin")
print(f"  Range queries:  10K prefix-scans, avg {group_sizes[rand_groups].mean():.0f} keys/scan")

save_styled_plot(comp_keys, "Composite (300 groups, power-law sizes)", "composite_distribution.png")

# ── Sanity checks ──────────────────────────────────────────────────────────────

print("\nRunning sanity checks...")

d    = np.fromfile(f"{DATA_DIR}/duplicate_1M.bin",               dtype=np.int64)
c    = np.fromfile(f"{DATA_DIR}/composite_1M.bin",               dtype=np.int64)
pq_d = np.fromfile(f"{DATA_DIR}/point_queries_duplicate_20K.bin",  dtype=np.int64)
pq_c = np.fromfile(f"{DATA_DIR}/point_queries_composite_100K.bin", dtype=np.int64)

assert len(d)    == N
assert len(c)    == N
assert len(pq_d) == n_pq
assert len(pq_c) == 100_000
assert np.all(np.isin(pq_d, np.unique(d))), "duplicate point queries not in key set"
assert np.all(np.isin(pq_c, c)),            "composite point queries not in key set"
assert np.all(np.diff(d) >= 0),             "duplicate keys not sorted"
assert np.all(np.diff(c) >= 0),             "composite keys not sorted"

print("All checks passed.")
print("\nDataset generation complete.")

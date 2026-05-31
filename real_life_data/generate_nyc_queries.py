import numpy as np
import os
import sys

SEED           = 42
POINT_QUERIES  = 100_000
RANGE_QUERIES  = 10_000
RANGE_WIDTH_PCT = 0.01          

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else \
    os.path.join(os.path.dirname(__file__),
                 "../learned_index_benchmark/build")

keys_path = os.path.join(OUT_DIR, "pickup_time.bin")
if not os.path.exists(keys_path):
    keys_path = os.path.join(OUT_DIR, "pickup_time_dedup.bin")
    if not os.path.exists(keys_path):
        print(f"ERROR: cannot find pickup_time.bin in {OUT_DIR}")
        sys.exit(1)

print(f"Reading keys from {keys_path} ...")
keys = np.fromfile(keys_path, dtype=np.int64)
keys = np.unique(keys)         
print(f"  {len(keys):,} unique keys  range [{keys[0]}, {keys[-1]}]")

rng = np.random.default_rng(SEED)

point_q = rng.choice(keys, size=POINT_QUERIES, replace=False)
point_q = np.sort(point_q).astype(np.int64)

out_point = os.path.join(OUT_DIR, "point_queries_nyc_100K.bin")
point_q.tofile(out_point)
print(f"  Wrote {len(point_q):,} point queries → {out_point}")

range_width = int((keys[-1] - keys[0]) * RANGE_WIDTH_PCT)
lo = rng.integers(keys[0], keys[-1] - range_width, size=RANGE_QUERIES)
hi = lo + range_width
pairs = np.stack([lo, hi], axis=1).astype(np.int64)  

out_range = os.path.join(OUT_DIR, "range_queries_nyc_10K.bin")
pairs.tofile(out_range)
print(f"  Wrote {len(pairs):,} range queries  (width={range_width:,}) → {out_range}")

assert len(point_q) == POINT_QUERIES
assert np.all(np.isin(point_q, keys)), "some point queries not in key set"
assert pairs.shape == (RANGE_QUERIES, 2)
assert np.all(pairs[:, 1] > pairs[:, 0])
print("Sanity checks passed.")

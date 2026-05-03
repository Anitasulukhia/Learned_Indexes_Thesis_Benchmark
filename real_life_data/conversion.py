import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

PLOT_DIR = "../plots"
filename = "pickup_time_distribution.png"

os.makedirs(PLOT_DIR, exist_ok=True)

df = pd.read_csv(
    "2023_Yellow_Taxi_Trip_Data_20260317.csv",
    usecols=["tpep_pickup_datetime"]
)

dt = pd.to_datetime(
    df["tpep_pickup_datetime"],
    format="%m/%d/%Y %I:%M:%S %p",
    errors="coerce"
)

dt = dt.dropna()
ts = np.sort((dt.astype("int64") // 10**9).to_numpy(dtype=np.int64))
ts.tofile("pickup_time.bin")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].hist(ts, bins=200, color="steelblue", edgecolor="none")
axes[0].set_title("Key Distribution (Histogram)")
axes[0].set_xlabel("Unix Timestamp")
axes[0].set_ylabel("Frequency")

cdf_x = ts
cdf_y = np.arange(1, len(ts) + 1) / len(ts)
axes[1].plot(cdf_x, cdf_y, linewidth=0.8, color="steelblue")
axes[1].set_title("Empirical CDF")
axes[1].set_xlabel("Unix Timestamp")
axes[1].set_ylabel("F(x)")

plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/{filename}", dpi=150)
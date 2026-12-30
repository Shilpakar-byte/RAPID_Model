#!/usr/bin/env python3
"""
Compares RAPID's routed discharge at reach 3 (the outlet, rivid=3) against
your real observed gauge record -- the actual end-to-end validation of the
whole pipeline: LSTM -> per-subbasin inflow -> RAPID routing -> outlet.

IMPORTANT: compares against reach_3 from Qout_real.nc (the ROUTED output),
NOT any individual subbasin_X_discharge_prediction.csv file. Those are raw
LSTM predictions per subbasin BEFORE routing -- they are RAPID's inputs, not
its output, and are not directly comparable to a gauge at the outlet.
"""
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

QOUT_PATH = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_real\Qout_real.nc"
OBSERVED_PATH = r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\observed_discharge.csv"  # adjust to your real path
OUTPUT_PLOT_PATH = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_real\reach3_vs_gauge.png"

# --- Load routed reach 3 from Qout_real.nc ---
ds = Dataset(QOUT_PATH)
qout = ds.variables['Qout'][:]
rivid = ds.variables['rivid'][:]
time_seconds = ds.variables['time'][:]
time_units = ds.variables['time'].units  # e.g. "seconds since 1996-12-30T00:00:00"
start_str = time_units.replace("seconds since ", "")
start_date = pd.to_datetime(start_str)
dates = start_date + pd.to_timedelta(time_seconds, unit='s')

reach3_col = list(rivid).index(3)
reach3_series = qout[:, reach3_col]

routed_df = pd.DataFrame({"date": dates, "routed_m3s": reach3_series})
routed_df["date"] = routed_df["date"].dt.normalize()  # strip any sub-day time component

# --- Load observed gauge record ---
obs_df = pd.read_csv(OBSERVED_PATH)
obs_df["date"] = pd.to_datetime(obs_df["valid_time"], format="%m/%d/%Y")
obs_df = obs_df.rename(columns={"Discharge": "observed_m3s"})[["date", "observed_m3s"]]

# --- Align on shared dates ---
merged = pd.merge(routed_df, obs_df, on="date", how="inner").sort_values("date").reset_index(drop=True)
print(f"Aligned {len(merged)} shared dates out of {len(routed_df)} routed / {len(obs_df)} observed")
print(f"Comparison period: {merged['date'].min().date()} to {merged['date'].max().date()}")

if len(merged) == 0:
    raise ValueError("No overlapping dates between routed output and observed record -- check date formats/ranges.")

# --- Metrics ---
rmse = np.sqrt(mean_squared_error(merged["observed_m3s"], merged["routed_m3s"]))
mae = mean_absolute_error(merged["observed_m3s"], merged["routed_m3s"])
r2 = r2_score(merged["observed_m3s"], merged["routed_m3s"])

# KGE (Kling-Gupta Efficiency) -- the standard metric this whole project has
# been benchmarked against (Yang et al. 2025 uses this for Grid LSTM-RAPID)
obs_mean, sim_mean = merged["observed_m3s"].mean(), merged["routed_m3s"].mean()
obs_std, sim_std = merged["observed_m3s"].std(), merged["routed_m3s"].std()
r = np.corrcoef(merged["observed_m3s"], merged["routed_m3s"])[0, 1]
beta = sim_mean / obs_mean          # bias ratio
alpha = sim_std / obs_std           # variability ratio
kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

print("\n=== Validation metrics: RAPID-routed reach 3 vs. observed gauge ===")
print(f"RMSE:  {rmse:.4f} m3/s")
print(f"MAE:   {mae:.4f} m3/s")
print(f"R2:    {r2:.4f}")
print(f"KGE:   {kge:.4f}  (r={r:.3f}, alpha={alpha:.3f}, beta={beta:.3f})")
print(f"\nMean observed: {obs_mean:.3f} m3/s  |  Mean routed: {sim_mean:.3f} m3/s")
print(f"Std observed:  {obs_std:.3f} m3/s  |  Std routed:  {sim_std:.3f} m3/s")

# --- Plot ---
fig, ax = plt.subplots(figsize=(16, 6))
ax.plot(merged["date"], merged["observed_m3s"], label="Observed (gauge)", color="black", linewidth=1, alpha=0.8)
ax.plot(merged["date"], merged["routed_m3s"], label="RAPID routed (reach 3)", color="#0f6e56", linewidth=1, alpha=0.8)
ax.set_xlabel("Date")
ax.set_ylabel("Discharge (m3/s)")
ax.set_title(f"Reach 3 (outlet): RAPID-routed vs. observed  |  KGE={kge:.3f}, R2={r2:.3f}")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_PLOT_PATH, dpi=150)
print(f"\nPlot saved to {OUTPUT_PLOT_PATH}")
plt.show()

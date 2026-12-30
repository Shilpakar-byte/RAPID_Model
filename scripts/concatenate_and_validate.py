#!/usr/bin/env python3
"""
Stitches all chunk_XXX/Qout_chunk.nc files back into one continuous discharge
series, then re-runs the reach 3 vs. gauge validation to check whether
chunked/chained runs fixed the long-simulation corruption we isolated
(107-day test: r=0.9998, full 6087-day run: r=0.04).
"""
import os
import re
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

CHUNKS_ROOT = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_literature_chunks"
OBSERVED_PATH = r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\observed_discharge.csv"
OUTPUT_CSV_PATH = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_literature_chunks\Qout_lit_stitched.csv"

# --- Find all chunk folders in order ---
chunk_dirs = sorted(
    [d for d in os.listdir(CHUNKS_ROOT) if re.match(r"chunk_\d+", d) and os.path.isdir(os.path.join(CHUNKS_ROOT, d))]
)
print(f"Found {len(chunk_dirs)} chunks: {chunk_dirs[0]} ... {chunk_dirs[-1]}")

all_rows = []
for chunk_name in chunk_dirs:
    qout_path = os.path.join(CHUNKS_ROOT, chunk_name, "Qout_chunk.nc")
    if not os.path.exists(qout_path):
        print(f"⚠️  Missing {qout_path} -- skipping (did this chunk fail to run?)")
        continue

    ds = Dataset(qout_path)
    qout = ds.variables['Qout'][:]
    rivid = ds.variables['rivid'][:]
    time_seconds = ds.variables['time'][:]
    start_date = pd.to_datetime(ds.variables['time'].units.replace("seconds since ", ""))
    dates = (start_date + pd.to_timedelta(time_seconds, unit='s')).normalize()

    reach1_col = list(rivid).index(1)
    reach2_col = list(rivid).index(2)
    reach3_col = list(rivid).index(3)

    chunk_df = pd.DataFrame({
        "date": dates,
        "reach_1": qout[:, reach1_col],
        "reach_2": qout[:, reach2_col],
        "reach_3": qout[:, reach3_col],
    })
    all_rows.append(chunk_df)
    print(f"  {chunk_name}: {len(chunk_df)} days, {chunk_df['date'].min().date()} to {chunk_df['date'].max().date()}")

stitched = pd.concat(all_rows, ignore_index=True).sort_values("date").reset_index(drop=True)

# Sanity check: no duplicate dates (would indicate overlapping chunks) and no gaps
n_dupes = stitched["date"].duplicated().sum()
expected_days = (stitched["date"].max() - stitched["date"].min()).days + 1
print(f"\nStitched record: {len(stitched)} days, {stitched['date'].min().date()} to {stitched['date'].max().date()}")
print(f"Duplicate dates: {n_dupes}  |  Expected continuous days: {expected_days}  |  Actual rows: {len(stitched)}")
if n_dupes > 0:
    print("⚠️  Duplicate dates found -- chunks may overlap, check chunk boundaries")
if len(stitched) != expected_days:
    print("⚠️  Gap detected -- some days are missing between chunks")

stitched.to_csv(OUTPUT_CSV_PATH, index=False)
print(f"\n✅ Saved stitched series to {OUTPUT_CSV_PATH}")

# --- Now the real test: compare stitched reach 3 against the observed gauge ---
obs_df = pd.read_csv(OBSERVED_PATH)
obs_df["date"] = pd.to_datetime(obs_df["valid_time"], format="%m/%d/%Y")
obs_df = obs_df.rename(columns={"Discharge": "observed_m3s"})[["date", "observed_m3s"]]

merged = pd.merge(stitched[["date", "reach_3"]], obs_df, on="date", how="inner")
print(f"\nAligned {len(merged)} shared dates: {merged['date'].min().date()} to {merged['date'].max().date()}")

obs = merged["observed_m3s"].values
sim = merged["reach_3"].values
rmse = np.sqrt(mean_squared_error(obs, sim))
mae = mean_absolute_error(obs, sim)
r2 = r2_score(obs, sim)
r = np.corrcoef(obs, sim)[0, 1]
beta = sim.mean() / obs.mean()
alpha = sim.std() / obs.std()
kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

print("\n=== FINAL VALIDATION: chunked/chained reach 3 vs. observed gauge ===")
print(f"RMSE: {rmse:.4f}  MAE: {mae:.4f}  R2: {r2:.4f}")
print(f"KGE:  {kge:.4f}  (r={r:.3f}, alpha={alpha:.3f}, beta={beta:.3f})")
print(f"Mean obs: {obs.mean():.3f}  Mean sim: {sim.mean():.3f}  |  Std obs: {obs.std():.3f}  Std sim: {sim.std():.3f}")

print("\nFor comparison, previous results on this project:")
print("  Single 6087-day run:        r=0.138, KGE=-0.014, R2=-0.225")
print("  Raw unrouted sum:           r=0.415, KGE=0.199,  R2=0.093")
print("  107-day isolated test:      r=0.9998 (proved routing itself works)")

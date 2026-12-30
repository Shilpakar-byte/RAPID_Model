#!/usr/bin/env python3
"""
Decisive isolation test: reach 1 has NO upstream contributions -- it's pure
Muskingum self-routing of its own qlat. If RAPID's routing is behaving
correctly, routed reach 1 should correlate very strongly (typically r > 0.9)
with its own raw, unrouted input (subbasin_0's prediction), since it's just
a smoothed/delayed version of the same signal.

If this simple, single-reach case ALSO shows degraded correlation, the
problem is in RAPID's routing computation itself (or the k/x values feeding
it), not in how multiple reaches combine through the network matrix.
"""
import numpy as np
import pandas as pd
from netCDF4 import Dataset

QOUT_PATH = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_real\Qout_real.nc"
SUBBASIN_PRED_DIR = r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions"

ds = Dataset(QOUT_PATH)
qout = ds.variables['Qout'][:]
rivid = ds.variables['rivid'][:]
time_seconds = ds.variables['time'][:]
start_date = pd.to_datetime(ds.variables['time'].units.replace("seconds since ", ""))
dates = (start_date + pd.to_timedelta(time_seconds, unit='s')).normalize()

reach1_col = list(rivid).index(1)
routed_reach1 = pd.DataFrame({"date": dates, "routed_m3s": qout[:, reach1_col]})

raw_sub0 = pd.read_csv(f"{SUBBASIN_PRED_DIR}\\subbasin_0_discharge_prediction.csv", parse_dates=["date"])
raw_sub0 = raw_sub0.rename(columns={"discharge_m3s": "raw_m3s"})

merged = pd.merge(routed_reach1, raw_sub0, on="date", how="inner").sort_values("date").reset_index(drop=True)
print(f"Aligned {len(merged)} dates: {merged['date'].min().date()} to {merged['date'].max().date()}")

r = np.corrcoef(merged["raw_m3s"], merged["routed_m3s"])[0, 1]
print(f"\nCorrelation between reach 1's RAW input and its own ROUTED output: r = {r:.4f}")
print(f"Raw mean:    {merged['raw_m3s'].mean():.4f}  |  Routed mean:    {merged['routed_m3s'].mean():.4f}")
print(f"Raw std:     {merged['raw_m3s'].std():.4f}  |  Routed std:     {merged['routed_m3s'].std():.4f}")

print("\nFirst 10 days, raw vs routed side by side:")
print(merged[["date", "raw_m3s", "routed_m3s"]].head(10).to_string(index=False))

print("\nA random 10-day window mid-record, raw vs routed side by side:")
mid = len(merged) // 2
print(merged[["date", "raw_m3s", "routed_m3s"]].iloc[mid:mid+10].to_string(index=False))

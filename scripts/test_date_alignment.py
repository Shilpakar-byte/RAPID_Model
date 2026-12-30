#!/usr/bin/env python3
"""
Tests whether Qout's timestamps are offset by 1 (or more) days relative to
qlat's, which would explain why routing collapses correlation (r: 0.415 -> 0.138)
while barely changing mean/std -- the signature of comparing right values
against wrong days, not a real routing effect.
"""
import numpy as np
import pandas as pd
from netCDF4 import Dataset

QOUT_PATH = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_real\Qout_real.nc"
OBSERVED_PATH = r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\observed_discharge.csv"

# --- First: inspect time_bnds directly to see the actual convention ---
ds = Dataset(QOUT_PATH)
time_vals = ds.variables['time'][:5]
time_bnds = ds.variables['time_bnds'][:5]
print("Raw 'time' values (seconds):", time_vals)
print("Raw 'time_bnds' values (seconds), each row is [start, end] of the averaging period:")
print(time_bnds)
print()

qout = ds.variables['Qout'][:]
rivid = ds.variables['rivid'][:]
time_seconds = ds.variables['time'][:]
start_date = pd.to_datetime(ds.variables['time'].units.replace("seconds since ", ""))
dates = (start_date + pd.to_timedelta(time_seconds, unit='s')).normalize()
reach3_col = list(rivid).index(3)
routed_df = pd.DataFrame({"date": dates, "routed_m3s": qout[:, reach3_col]})

obs_df = pd.read_csv(OBSERVED_PATH)
obs_df["date"] = pd.to_datetime(obs_df["valid_time"], format="%m/%d/%Y")
obs_df = obs_df.rename(columns={"Discharge": "observed_m3s"})[["date", "observed_m3s"]]

# --- Try shifting routed dates by -2 to +2 days and see which shift maximizes correlation ---
print("Testing date shifts (in days) to find the true alignment:")
print(f"{'shift':>6} {'n_overlap':>10} {'r':>8}")
for shift in range(-3, 4):
    shifted = routed_df.copy()
    shifted["date"] = shifted["date"] + pd.Timedelta(days=shift)
    merged = pd.merge(shifted, obs_df, on="date", how="inner")
    if len(merged) > 30:
        r = np.corrcoef(merged["observed_m3s"], merged["routed_m3s"])[0, 1]
        print(f"{shift:>6} {len(merged):>10} {r:>8.4f}")

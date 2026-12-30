#!/usr/bin/env python3
"""
Builds a SHORT qlat.nc covering just ~100 days around the Aug 2005 window
where routing was seen to be "stuck", starting the time index fresh at 0
(as if this were a brand new short simulation). This isolates whether the
corruption is specific to LONG simulations (a bug in this RAPID build) or
happens even in a short run under high-flow conditions.
"""
import pandas as pd
import numpy as np
from netCDF4 import Dataset

PREDICTION_FILES = {
    0: r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions\subbasin_0_discharge_prediction.csv",
    1: r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions\subbasin_1_discharge_prediction.csv",
    2: r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions\subbasin_2_discharge_prediction.csv",
}
OUTPUT_QLAT_PATH = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_short\qlat_short.nc"

START_DATE = "2005-07-01"
END_DATE = "2005-10-15"
SECONDS_PER_DAY = 86400

dfs = {}
for basinid, path in PREDICTION_FILES.items():
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)].sort_values("date").reset_index(drop=True)
    dfs[basinid] = df
    print(f"basinid={basinid}: {len(df)} rows in short window")

merged = dfs[0][["date", "discharge_m3s"]].rename(columns={"discharge_m3s": "q_0"})
for basinid in [1, 2]:
    merged = pd.merge(merged, dfs[basinid][["date", "discharge_m3s"]].rename(columns={"discharge_m3s": f"q_{basinid}"}), on="date")

print(f"Aligned short window: {len(merged)} days, {merged['date'].min().date()} to {merged['date'].max().date()}")

for basinid in [0, 1, 2]:
    merged[f"vol_{basinid}"] = merged[f"q_{basinid}"] * SECONDS_PER_DAY

n_steps = len(merged)
rivid_order = [1, 2, 3]
m3_riv = np.zeros((n_steps, 3), dtype=np.float32)
for basinid in [0, 1, 2]:
    m3_riv[:, rivid_order.index(basinid + 1)] = merged[f"vol_{basinid}"].values

import os
os.makedirs(os.path.dirname(OUTPUT_QLAT_PATH), exist_ok=True)
with Dataset(OUTPUT_QLAT_PATH, "w", format="NETCDF4") as ds:
    ds.createDimension("Time", n_steps)
    ds.createDimension("rivid", 3)
    rivid_var = ds.createVariable("rivid", "i4", ("rivid",))
    rivid_var[:] = rivid_order
    time_var = ds.createVariable("time", "f8", ("Time",))
    time_var.units = f"seconds since {merged['date'].iloc[0].isoformat()}"
    time_var[:] = [i * SECONDS_PER_DAY for i in range(n_steps)]
    m3_var = ds.createVariable("m3_riv", "f4", ("Time", "rivid"))
    m3_var.long_name = "accumulated lateral inflow volume over the time step"
    m3_var.units = "m3"
    m3_var[:, :] = m3_riv

print(f"\n✅ Wrote {OUTPUT_QLAT_PATH}")
print(f"   ZS_TauM should be: {n_steps * SECONDS_PER_DAY}")
print(f"   ZS_TauO should be: {n_steps * SECONDS_PER_DAY}")
print(f"   Time span: {merged['date'].min().date()} to {merged['date'].max().date()}")
print(f"\n   Reach 1's raw discharge range in this window: {merged['q_0'].min():.3f} to {merged['q_0'].max():.3f} m3/s")

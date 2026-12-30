#!/usr/bin/env python3
"""
Assembles the 3 real per-subbasin discharge predictions into a RAPID-format
qlat.nc, replacing qlat_template.nc's random placeholder values.

Reach ID mapping (established when rapid_connect.csv was built):
    basinid 0 (Subbasin-1, area 52.08 km2) -> linkno 0 -> rvid 1
    basinid 1 (Subbasin-2, area 6.41 km2)  -> linkno 1 -> rvid 2
    basinid 2 (Subbasin-3, area 8.74 km2)  -> linkno 2 -> rvid 3 (outlet)
i.e. rvid = basinid + 1, same shift applied throughout this project to avoid
colliding with RAPID's "0 = none" convention.
"""
import pandas as pd
import numpy as np
from netCDF4 import Dataset
from datetime import datetime
import os

# basinid -> path to that subbasin's discharge_prediction.csv
PREDICTION_FILES = {
    0: r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions\subbasin_0_discharge_prediction.csv",
    1: r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions\subbasin_1_discharge_prediction.csv",
    2: r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions\subbasin_2_discharge_prediction.csv",
}
OUTPUT_QLAT_PATH = r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\rapid_run\qlat_real.nc"

SECONDS_PER_DAY = 86400

# --- Load and align all 3 subbasins on shared dates ---
dfs = {}
for basinid, path in PREDICTION_FILES.items():
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    dfs[basinid] = df
    print(f"basinid={basinid}: {len(df)} rows, {df['date'].min().date()} to {df['date'].max().date()}")

# Inner-join on date so all 3 series cover EXACTLY the same days -- if any
# subbasin has a slightly different available range, this trims to the
# overlap rather than silently misaligning rows.
merged = dfs[0][["date", "discharge_m3s"]].rename(columns={"discharge_m3s": "q_0"})
for basinid in [1, 2]:
    merged = pd.merge(
        merged,
        dfs[basinid][["date", "discharge_m3s"]].rename(columns={"discharge_m3s": f"q_{basinid}"}),
        on="date", how="inner"
    )

n_dropped = len(dfs[0]) - len(merged)
if n_dropped > 0:
    print(f"⚠️  {n_dropped} dates dropped during alignment (subbasins didn't fully overlap in date range)")
print(f"✅ Aligned to {len(merged)} common daily timesteps: {merged['date'].min().date()} to {merged['date'].max().date()}")

# --- Convert discharge (m3/s) to volume (m3) accumulated over each daily timestep ---
# RAPID's m3_riv variable expects accumulated volume per time step, not a rate.
for basinid in [0, 1, 2]:
    merged[f"vol_{basinid}"] = merged[f"q_{basinid}"] * SECONDS_PER_DAY

# --- Build rivid-ordered array: rvid 1,2,3 <- basinid 0,1,2 ---
n_steps = len(merged)
n_reaches = 3
rivid_order = [1, 2, 3]  # matches rapid_connect.csv order
m3_riv = np.zeros((n_steps, n_reaches), dtype=np.float32)
for basinid in [0, 1, 2]:
    rvid_col_index = rivid_order.index(basinid + 1)
    m3_riv[:, rvid_col_index] = merged[f"vol_{basinid}"].values

start_date = merged["date"].iloc[0].to_pydatetime()

# --- Write qlat_real.nc ---
os.makedirs(os.path.dirname(OUTPUT_QLAT_PATH), exist_ok=True)
with Dataset(OUTPUT_QLAT_PATH, "w", format="NETCDF4") as ds:
    ds.createDimension("Time", n_steps)
    ds.createDimension("rivid", n_reaches)

    rivid_var = ds.createVariable("rivid", "i4", ("rivid",))
    rivid_var[:] = rivid_order
    rivid_var.long_name = "unique ID for each river reach, matches rapid_connect.csv"

    time_var = ds.createVariable("time", "f8", ("Time",))
    time_var.units = f"seconds since {start_date.isoformat()}"
    time_var[:] = [i * SECONDS_PER_DAY for i in range(n_steps)]

    m3_var = ds.createVariable("m3_riv", "f4", ("Time", "rivid"))
    m3_var.long_name = "accumulated lateral inflow volume over the time step"
    m3_var.units = "m3"
    m3_var[:, :] = m3_riv

print(f"\n✅ Wrote {OUTPUT_QLAT_PATH}")
print(f"   Dimensions: Time={n_steps}, rivid={n_reaches}")
print(f"   rivid order: {rivid_order}")
print(f"\n⚠️  IMPORTANT: update rapid_namelist's temporal section to match this record length:")
print(f"   ZS_TauM = {n_steps * SECONDS_PER_DAY}   (was 864000 for the 10-step placeholder test)")
print(f"   ZS_TauO = {n_steps * SECONDS_PER_DAY}")
print(f"   Vlat_file = './qlat_real.nc'   (was './qlat_template.nc')")

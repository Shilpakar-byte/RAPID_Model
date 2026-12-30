#!/usr/bin/env python3
"""
Build RAPID input files (rapid_connect.csv, riv_bas_id.csv, weight table)
from TauDEM-style reach and basin CSVs for Upper Mailung.

Input files expected (as uploaded):
    UM_Reach_1.csv  -- columns include: linkno, dslinkno, uslinkno1, uslinkno2, uscontarea, ...
    UM_Basin_1.csv  -- columns include: basinid, area_sqkm, ...

Key detail: TauDEM's linkno starts at 0, but RAPID's connectivity format
uses 0 to mean "no upstream / no downstream". So every reach ID here is
shifted by +1 (reach_id = linkno + 1) before being written out, and any
-1 placeholder (no reach) becomes 0.
"""
import pandas as pd
import numpy as np
import os

REACH_CSV = "/mnt/user-data/uploads/UM_Reach_1.csv"
BASIN_CSV = "/mnt/user-data/uploads/UM_Basin_1.csv"
OUT_DIR = "/mnt/user-data/outputs"

reach = pd.read_csv(REACH_CSV)
basin = pd.read_csv(BASIN_CSV)

# --- Shift IDs by +1 to avoid colliding with RAPID's "0 = none" convention ---
def shift_id(x):
    x = int(x)
    return 0 if x == -1 else x + 1

reach["rvid"] = reach["linkno"].apply(shift_id)
reach["ds_rvid"] = reach["dslinkno"].apply(shift_id)
reach["us_rvid1"] = reach["uslinkno1"].apply(shift_id)
reach["us_rvid2"] = reach["uslinkno2"].apply(shift_id)

# Max upstream reaches feeding into any single reach in this file
max_upstream = 2  # this network only has uslinkno1 / uslinkno2

# --- Build rapid_connect.csv ---
# Columns: FEATUREID, NextDownID, CountUpstreamID, UpstreamID1, UpstreamID2, ...
rows = []
for _, r in reach.sort_values("rvid").iterrows():
    ups = [r["us_rvid1"], r["us_rvid2"]]
    ups_nonzero = [u for u in ups if u != 0]
    count_up = len(ups_nonzero)
    padded_ups = ups_nonzero + [0] * (max_upstream - count_up)
    rows.append([r["rvid"], r["ds_rvid"], count_up] + padded_ups)

connect_cols = ["FEATUREID", "NextDownID", "CountUpstreamID"] + \
               [f"UpstreamID{i+1}" for i in range(max_upstream)]
connect_df = pd.DataFrame(rows, columns=connect_cols)
connect_path = os.path.join(OUT_DIR, "rapid_connect.csv")
connect_df.to_csv(connect_path, index=False, header=False)
print(f"Wrote {connect_path}")
print(connect_df)

# --- Build riv_bas_id.csv ---
# List of reach IDs in this basin, with drainage area (using uscontarea, m2 -> km2)
# --- Build riv_bas_id.csv ---
# CORRECTED FORMAT: RAPID's Fortran list-directed reader expects a single
# column of reach IDs only -- a second (area) column silently corrupts every
# downstream value via a garbled sequential read. This was the actual root
# cause behind a long routing-instability investigation on this project.
riv_bas_df = reach[["rvid"]].copy().sort_values("rvid")
riv_bas_path = os.path.join(OUT_DIR, "riv_bas_id.csv")
riv_bas_df.to_csv(riv_bas_path, index=False, header=False)
print(f"\nWrote {riv_bas_path}")
print(riv_bas_df)

# --- Build weight table (1:1 subcatchment -> reach, since basinid == linkno) ---
# basinid in UM_Basin_1.csv lines up directly with linkno in UM_Reach_1.csv
basin["rvid"] = basin["basinid"].apply(shift_id)
weight_df = basin[["rvid", "name", "area_sqkm"]].copy()
weight_df["npoints"] = 1          # one inflow source (your subcatchment-averaged forcing) per reach
weight_df["weight"] = 1.0         # full weight since it's 1:1, not fractional grid overlap
weight_df = weight_df.rename(columns={"name": "subcatchment_name"})
weight_df = weight_df[["rvid", "subcatchment_name", "npoints", "weight", "area_sqkm"]].sort_values("rvid")
weight_path = os.path.join(OUT_DIR, "weight_table.csv")
weight_df.to_csv(weight_path, index=False)
print(f"\nWrote {weight_path}")
print(weight_df)

# --- Sanity check: does the outlet reach's upstream area match the sum of subbasins? ---
outlet = reach.loc[reach["ds_rvid"] == 0]
if not outlet.empty:
    outlet_id = outlet.iloc[0]["rvid"]
    outlet_area = outlet.iloc[0]["dscontarea"] / 1e6
    total_subbasin_area = basin["area_sqkm"].sum()
    print(f"\nOutlet reach ID: {outlet_id}")
    print(f"Outlet dscontarea (km2): {outlet_area:.2f}")
    print(f"Sum of all subbasin areas (km2): {total_subbasin_area:.2f}")
    print("These should match closely -- confirms the network and subbasins are consistent.")

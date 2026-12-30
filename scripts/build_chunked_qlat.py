#!/usr/bin/env python3
"""
Splits the full multi-year qlat record into yearly chunks, each with its own
folder and namelist, chained together via RAPID's Qinit/Qfinal continuity
feature so the river's state carries over between chunks instead of each
chunk restarting from zero flow.

This works around the long-simulation output corruption we isolated (proven
by the short-window test: r=0.9998 for a 107-day run vs r=0.04 for the full
6087-day run) -- rather than one giant run, RAPID does many short, verified-
reliable runs instead, each picking up where the last one ended.

Output structure:
    rapid_run_chunks/
        chunk_001/  (1996 partial) -- rapid_connect.csv, riv_bas_id.csv, k.csv,
                     x.csv, qlat_chunk.nc, rapid_namelist
        chunk_002/  (1997)         -- same, + Qinit_file pointing to
                     '../chunk_001/Qfinal.nc'
        ...
        run_all_chunks.sh  -- runs every chunk in order in one command
"""
import os
import shutil
import pandas as pd
import numpy as np
from netCDF4 import Dataset

PREDICTION_FILES = {
    0: r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions\subbasin_0_discharge_prediction.csv",
    1: r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions\subbasin_1_discharge_prediction.csv",
    2: r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions\subbasin_2_discharge_prediction.csv",
}
STATIC_FILES_DIR = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_literature"  # has rapid_connect.csv, riv_bas_id.csv, k.csv, x.csv
OUTPUT_ROOT = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_literature_chunks"

STATIC_FILES = ["rapid_connect.csv", "riv_bas_id.csv", "k.csv", "x.csv"]
SECONDS_PER_DAY = 86400

NAMELIST_TEMPLATE = """&NL_namelist

BS_opt_Qinit           = {qinit_flag}
BS_opt_Qfinal          = .true.
BS_opt_V               = .false.
BS_opt_hum              = .false.
BS_opt_for              = .false.
BS_opt_dam              = .false.
BS_opt_influence        = .false.
BS_opt_uq                = .false.

IS_opt_routing         = 1
IS_opt_run             = 1
IS_opt_phi             = 1

IS_riv_tot             = 3
rapid_connect_file     = './rapid_connect.csv'
Vlat_file              = './qlat_chunk.nc'
IS_max_up              = 2

IS_riv_bas             = 3
riv_bas_id_file        = './riv_bas_id.csv'

Qinit_file             = '{qinit_file}'
Qfinal_file            = './Qfinal.nc'

k_file                 = './k.csv'
x_file                 = './x.csv'

Qout_file              = './Qout_chunk.nc'

ZS_TauR                = 86400
ZS_dtR                 = 900
ZS_TauM                = {tau_m}
ZS_dtM                 = 86400
ZS_TauO                = {tau_m}
ZS_dtO                 = 86400

/
"""

# --- Load full-record predictions ---
dfs = {}
for basinid, path in PREDICTION_FILES.items():
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    dfs[basinid] = df

merged = dfs[0][["date", "discharge_m3s"]].rename(columns={"discharge_m3s": "q_0"})
for basinid in [1, 2]:
    merged = pd.merge(merged, dfs[basinid][["date", "discharge_m3s"]].rename(columns={"discharge_m3s": f"q_{basinid}"}), on="date")
merged = merged.sort_values("date").reset_index(drop=True)
print(f"Full record: {len(merged)} days, {merged['date'].min().date()} to {merged['date'].max().date()}")

# --- Split into calendar-year chunks ---
merged["year"] = merged["date"].dt.year
year_groups = [g.reset_index(drop=True) for _, g in merged.groupby("year")]
print(f"Splitting into {len(year_groups)} yearly chunks")

os.makedirs(OUTPUT_ROOT, exist_ok=True)
chunk_dirs = []

for i, chunk_df in enumerate(year_groups, start=1):
    chunk_name = f"chunk_{i:03d}"
    chunk_dir = os.path.join(OUTPUT_ROOT, chunk_name)
    os.makedirs(chunk_dir, exist_ok=True)
    chunk_dirs.append(chunk_name)

    # Copy static network/parameter files (identical for every chunk)
    for fname in STATIC_FILES:
        shutil.copy(os.path.join(STATIC_FILES_DIR, fname), os.path.join(chunk_dir, fname))

    # Build this chunk's qlat.nc, time index reset to 0
    n_steps = len(chunk_df)
    rivid_order = [1, 2, 3]
    m3_riv = np.zeros((n_steps, 3), dtype=np.float32)
    for basinid in [0, 1, 2]:
        m3_riv[:, rivid_order.index(basinid + 1)] = chunk_df[f"q_{basinid}"].values * SECONDS_PER_DAY

    qlat_path = os.path.join(chunk_dir, "qlat_chunk.nc")
    with Dataset(qlat_path, "w", format="NETCDF4") as ds:
        ds.createDimension("Time", n_steps)
        ds.createDimension("rivid", 3)
        rivid_var = ds.createVariable("rivid", "i4", ("rivid",))
        rivid_var[:] = rivid_order
        time_var = ds.createVariable("time", "f8", ("Time",))
        time_var.units = f"seconds since {chunk_df['date'].iloc[0].isoformat()}"
        time_var[:] = [j * SECONDS_PER_DAY for j in range(n_steps)]
        m3_var = ds.createVariable("m3_riv", "f4", ("Time", "rivid"))
        m3_var.long_name = "accumulated lateral inflow volume over the time step"
        m3_var.units = "m3"
        m3_var[:, :] = m3_riv

    # Build this chunk's namelist -- first chunk has no initial flow file,
    # every later chunk reads the PREVIOUS chunk's Qfinal.nc via a relative path
    if i == 1:
        qinit_flag = ".false."
        qinit_file = ""
    else:
        qinit_flag = ".true."
        qinit_file = f"../{chunk_dirs[i-2]}/Qfinal.nc"

    namelist_content = NAMELIST_TEMPLATE.format(
        qinit_flag=qinit_flag,
        qinit_file=qinit_file,
        tau_m=n_steps * SECONDS_PER_DAY,
    )
    with open(os.path.join(chunk_dir, "rapid_namelist"), "w") as f:
        f.write(namelist_content)

    print(f"  {chunk_name}: {n_steps} days ({chunk_df['date'].iloc[0].date()} to {chunk_df['date'].iloc[-1].date()}), "
          f"Qinit={'none (first chunk)' if i==1 else qinit_file}")

# --- Build the single script that runs every chunk in order ---
run_all_path = os.path.join(OUTPUT_ROOT, "run_all_chunks.sh")
with open(run_all_path, "w", newline="\n") as f:
    f.write("#!/bin/bash\n")
    f.write("set -e\n")
    f.write("cd /mnt/input\n\n")
    for chunk_name in chunk_dirs:
        f.write(f"echo '--- Running {chunk_name} ---'\n")
        f.write(f"cd /mnt/input/{chunk_name}\n")
        f.write("mpiexec -n 1 /home/rapid/src/rapid -namelist ./rapid_namelist\n\n")
    f.write("echo 'All chunks complete.'\n")

print(f"\n✅ Built {len(chunk_dirs)} chunks in {OUTPUT_ROOT}")
print(f"✅ Wrote {run_all_path}")
print(f"\nNext: mount {OUTPUT_ROOT} into Docker, then inside the container run:")
print(f"  bash /mnt/input/run_all_chunks.sh")

#!/usr/bin/env python3
"""
Diagnostic: compares the gauge against BOTH the RAPID-routed reach 3 AND the
raw, unrouted sum of all 3 subbasins' predictions. If the raw sum ALSO
performs poorly, the problem is upstream (LSTM spatial transfer to
subbasins), not in RAPID's routing. If the raw sum performs meaningfully
better than the routed output, that points to a routing-side issue instead.
"""
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

QOUT_PATH = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_real\Qout_real.nc"
OBSERVED_PATH = r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\observed_discharge.csv"
SUBBASIN_PRED_DIR = r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions"

def compute_metrics(obs, sim, label):
    rmse = np.sqrt(mean_squared_error(obs, sim))
    mae = mean_absolute_error(obs, sim)
    r2 = r2_score(obs, sim)
    r = np.corrcoef(obs, sim)[0, 1]
    beta = sim.mean() / obs.mean()
    alpha = sim.std() / obs.std()
    kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    print(f"\n=== {label} ===")
    print(f"RMSE: {rmse:.4f}  MAE: {mae:.4f}  R2: {r2:.4f}")
    print(f"KGE:  {kge:.4f}  (r={r:.3f}, alpha={alpha:.3f}, beta={beta:.3f})")
    print(f"Mean obs: {obs.mean():.3f}  Mean sim: {sim.mean():.3f}  |  Std obs: {obs.std():.3f}  Std sim: {sim.std():.3f}")
    return {"rmse": rmse, "r2": r2, "kge": kge, "r": r}

# --- Observed gauge ---
obs_df = pd.read_csv(OBSERVED_PATH)
obs_df["date"] = pd.to_datetime(obs_df["valid_time"], format="%m/%d/%Y")
obs_df = obs_df.rename(columns={"Discharge": "observed_m3s"})[["date", "observed_m3s"]]

# --- RAPID-routed reach 3 ---
ds = Dataset(QOUT_PATH)
qout = ds.variables['Qout'][:]
rivid = ds.variables['rivid'][:]
time_seconds = ds.variables['time'][:]
start_date = pd.to_datetime(ds.variables['time'].units.replace("seconds since ", ""))
dates = (start_date + pd.to_timedelta(time_seconds, unit='s')).normalize()
reach3_col = list(rivid).index(3)
routed_df = pd.DataFrame({"date": dates, "routed_m3s": qout[:, reach3_col]})

# --- Raw unrouted sum of all 3 subbasins ---
sub0 = pd.read_csv(f"{SUBBASIN_PRED_DIR}\\subbasin_0_discharge_prediction.csv", parse_dates=["date"])
sub1 = pd.read_csv(f"{SUBBASIN_PRED_DIR}\\subbasin_1_discharge_prediction.csv", parse_dates=["date"])
sub2 = pd.read_csv(f"{SUBBASIN_PRED_DIR}\\subbasin_2_discharge_prediction.csv", parse_dates=["date"])
raw_sum = sub0[["date", "discharge_m3s"]].rename(columns={"discharge_m3s": "s0"})
raw_sum = raw_sum.merge(sub1[["date", "discharge_m3s"]].rename(columns={"discharge_m3s": "s1"}), on="date")
raw_sum = raw_sum.merge(sub2[["date", "discharge_m3s"]].rename(columns={"discharge_m3s": "s2"}), on="date")
raw_sum["raw_sum_m3s"] = raw_sum["s0"] + raw_sum["s1"] + raw_sum["s2"]

# --- Also check EACH subbasin individually against the gauge (unrouted) ---
merged_all = obs_df.merge(routed_df, on="date", how="inner").merge(raw_sum[["date", "raw_sum_m3s", "s0", "s1", "s2"]], on="date", how="inner")
print(f"Aligned {len(merged_all)} shared dates: {merged_all['date'].min().date()} to {merged_all['date'].max().date()}")

compute_metrics(merged_all["observed_m3s"].values, merged_all["routed_m3s"].values, "RAPID-routed reach 3 (through RAPID)")
compute_metrics(merged_all["observed_m3s"].values, merged_all["raw_sum_m3s"].values, "Raw UNROUTED sum of 3 subbasins (bypassing RAPID)")
compute_metrics(merged_all["observed_m3s"].values, merged_all["s0"].values, "Subbasin 0 alone (reach 1, largest headwater)")
compute_metrics(merged_all["observed_m3s"].values, merged_all["s2"].values, "Subbasin 2 alone (reach 3's own local contribution)")

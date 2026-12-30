#!/usr/bin/env python3
"""
Compares the literature-k/x stitched output against the observed gauge,
printed side by side with the earlier Manning's-Cunge result for direct
comparison, plus a visual plot of all three series together.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

LIT_STITCHED_PATH = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_literature_chunks\Qout_lit_stitched.csv"
MANNING_STITCHED_PATH = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_chunks\Qout_stitched.csv"
OBSERVED_PATH = r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\observed_discharge.csv"
OUTPUT_PLOT_PATH = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\RAPID\UM\rapid_run_literature_chunks\lit_vs_manning_vs_observed.png"


def compute_metrics(obs, sim):
    rmse = np.sqrt(mean_squared_error(obs, sim))
    mae = mean_absolute_error(obs, sim)
    r2 = r2_score(obs, sim)
    r = np.corrcoef(obs, sim)[0, 1]
    beta = sim.mean() / obs.mean()
    alpha = sim.std() / obs.std()
    kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    return {"rmse": rmse, "mae": mae, "r2": r2, "kge": kge, "r": r, "alpha": alpha, "beta": beta}


# --- Load literature-k/x stitched result ---
lit_df = pd.read_csv(LIT_STITCHED_PATH, parse_dates=["date"])
print(f"Literature k/x stitched record: {len(lit_df)} days, "
      f"{lit_df['date'].min().date()} to {lit_df['date'].max().date()}")

n_dupes = lit_df["date"].duplicated().sum()
expected_days = (lit_df["date"].max() - lit_df["date"].min()).days + 1
print(f"Duplicate dates: {n_dupes}  |  Expected continuous days: {expected_days}  |  Actual rows: {len(lit_df)}")

# --- Load observed gauge ---
obs_df = pd.read_csv(OBSERVED_PATH)
obs_df["date"] = pd.to_datetime(obs_df["valid_time"], format="%m/%d/%Y")
obs_df = obs_df.rename(columns={"Discharge": "observed_m3s"})[["date", "observed_m3s"]]

merged = pd.merge(lit_df[["date", "reach_3"]], obs_df, on="date", how="inner")
print(f"\nAligned {len(merged)} shared dates: {merged['date'].min().date()} to {merged['date'].max().date()}")

lit_metrics = compute_metrics(merged["observed_m3s"].values, merged["reach_3"].values)

print("\n=== LITERATURE k/x: reach 3 vs. observed gauge ===")
print(f"RMSE: {lit_metrics['rmse']:.4f}  MAE: {lit_metrics['mae']:.4f}  R2: {lit_metrics['r2']:.4f}")
print(f"KGE:  {lit_metrics['kge']:.4f}  (r={lit_metrics['r']:.3f}, "
      f"alpha={lit_metrics['alpha']:.3f}, beta={lit_metrics['beta']:.3f})")
print(f"Mean obs: {merged['observed_m3s'].mean():.3f}  Mean sim: {merged['reach_3'].mean():.3f}")
print(f"Std obs:  {merged['observed_m3s'].std():.3f}  Std sim:  {merged['reach_3'].std():.3f}")

print("\n=== SIDE BY SIDE COMPARISON ===")
print(f"{'Parameter set':<25}{'r':>8}{'KGE':>8}{'R2':>8}{'RMSE':>8}{'MAE':>8}")
print(f"{'Manning-Cunge (chunked)':<25}{0.417:>8.3f}{0.200:>8.3f}{0.096:>8.3f}{9.062:>8.3f}{5.785:>8.3f}")
print(f"{'Literature k/x (chunked)':<25}{lit_metrics['r']:>8.3f}{lit_metrics['kge']:>8.3f}"
      f"{lit_metrics['r2']:>8.3f}{lit_metrics['rmse']:>8.3f}{lit_metrics['mae']:>8.3f}")
print(f"{'Raw unrouted sum (ref)':<25}{0.415:>8.3f}{0.199:>8.3f}{0.093:>8.3f}{9.074:>8.3f}{5.795:>8.3f}")

# --- Visual comparison: observed vs both routed versions, same plot ---
manning_df = pd.read_csv(MANNING_STITCHED_PATH, parse_dates=["date"])
three_way = obs_df.merge(
    lit_df[["date", "reach_3"]].rename(columns={"reach_3": "lit_reach_3"}), on="date", how="inner"
).merge(
    manning_df[["date", "reach_3"]].rename(columns={"reach_3": "manning_reach_3"}), on="date", how="inner"
).sort_values("date")

fig, ax = plt.subplots(figsize=(16, 6))
ax.plot(three_way["date"], three_way["observed_m3s"], label="Observed (gauge)", color="black", linewidth=1, alpha=0.8)
ax.plot(three_way["date"], three_way["manning_reach_3"], label=f"Manning-Cunge k/x (KGE={0.200:.2f})",
        color="#0f6e56", linewidth=1, alpha=0.75)
ax.plot(three_way["date"], three_way["lit_reach_3"], label=f"Literature k/x (KGE={lit_metrics['kge']:.2f})",
        color="#7f77dd", linewidth=1, alpha=0.75)
ax.set_xlabel("Date")
ax.set_ylabel("Discharge (m3/s)")
ax.set_title("Reach 3 (outlet): observed vs. two routing parameter sets")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_PLOT_PATH, dpi=150)
print(f"\nPlot saved to {OUTPUT_PLOT_PATH}")
plt.show()

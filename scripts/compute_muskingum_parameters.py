#!/usr/bin/env python3
"""
Computes Muskingum k/x routing parameters using the Muskingum-Cunge method:
    k = reach_length / c            (c = kinematic wave celerity)
    x = 0.5 * (1 - q / (S0*c*Δx))   (clipped to [0, 0.5])
    c = (5/3) * V                    (wide-channel Manning's approximation)
    V from Manning's equation + continuity, using real reach slope and an
    estimated channel width from a standard downstream hydraulic geometry
    relation (B = 2.0 * Q^0.5).

Q_ref per reach: headwater reaches use their own mean predicted discharge;
the outlet reach uses its own local contribution PLUS both upstream means
(a rough steady-state approximation, not routed).

Writes k.csv and x.csv in RAPID's correct format: ONE ROW of comma-separated
values, ordered to match riv_bas_id.csv / rapid_connect.csv (rvid order).
"""
import pandas as pd
import numpy as np
import os

REACH_CSV = "/mnt/user-data/uploads/UM_Reach_1.csv"  # update to your real path
SUBBASIN_PRED_DIR = r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions"
OUT_DIR = "/mnt/user-data/outputs"  # update to your real rapid_run folder

N_MANNING = 0.045   # typical roughness for a rocky/cobble mountain stream
WIDTH_COEF = 2.0    # B = WIDTH_COEF * Q^0.5, standard downstream hydraulic geometry approximation


def shift_id(x):
    x = int(x)
    return 0 if x == -1 else x + 1


reach = pd.read_csv(REACH_CSV)
reach["rvid"] = reach["linkno"].apply(shift_id)
reach = reach.sort_values("rvid").reset_index(drop=True)

# --- Mean predicted discharge per subbasin (basinid = rvid - 1) ---
means = {}
for basinid in [0, 1, 2]:
    pred = pd.read_csv(os.path.join(SUBBASIN_PRED_DIR, f"subbasin_{basinid}_discharge_prediction.csv"))
    means[basinid + 1] = pred["discharge_m3s"].mean()  # keyed by rvid

outlet_rvid = int(reach.loc[reach["dslinkno"] == -1, "rvid"].iloc[0])
upstream_rvids = [r for r in reach["rvid"] if r != outlet_rvid]

k_values, x_values = [], []
for _, r in reach.iterrows():
    rvid = int(r["rvid"])
    L = r["length"]
    S = r["slope"]

    if rvid == outlet_rvid:
        Q = means[rvid] + sum(means[u] for u in upstream_rvids)
    else:
        Q = means[rvid]

    B = WIDTH_COEF * Q**0.5
    R = (Q * N_MANNING / (B * S**0.5))**0.6
    V = Q / (B * R)
    c = (5/3) * V
    K = L / c
    q = Q / B
    X = 0.5 * (1 - q / (S * c * L))
    X = max(0.0, min(0.5, X))

    k_values.append((rvid, K))
    x_values.append((rvid, X))
    print(f"Reach {rvid}: Q_ref={Q:.2f} m3/s, B={B:.2f}m, V={V:.3f} m/s, c={c:.3f} m/s -> K={K:.1f}s, X={X:.4f}")

# Sort by rvid, write in CORRECT single-row comma-separated format
k_values.sort(key=lambda t: t[0])
x_values.sort(key=lambda t: t[0])

with open(os.path.join(OUT_DIR, "k.csv"), "w") as f:
    f.write(",".join(f"{v:.1f}" for _, v in k_values))
with open(os.path.join(OUT_DIR, "x.csv"), "w") as f:
    f.write(",".join(f"{v:.4f}" for _, v in x_values))

print(f"\n✅ Wrote k.csv, x.csv to {OUT_DIR} (single-row format, rvid order {[r for r,_ in k_values]})")

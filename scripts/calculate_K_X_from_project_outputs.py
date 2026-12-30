#!/usr/bin/env python3
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

# Literature defaults: Andreadis width/depth, Allen celerity, Lin X baseline
N_MANNING = 0.035
BETA = 5.0 / 3.0

def load_prediction(pred_dir, basinid):
    p = Path(pred_dir) / f"subbasin_{basinid}_discharge_prediction.csv"
    df = pd.read_csv(p, parse_dates=["date"])
    df = df[["date", "discharge_m3s"]].dropna().sort_values("date")
    df["discharge_m3s"] = df["discharge_m3s"].clip(lower=0.0)
    return df

def q2yr(s):
    # Empirical 2-year return level: non-exceedance probability = 1 - 1/2 = 0.5
    annual_max = s.groupby(s.index.year).max()
    if len(annual_max) < 3:
        raise ValueError(f"Only {len(annual_max)} annual maxima; at least 3 are recommended.")
    return float(annual_max.quantile(0.5))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred-dir', required=True, help='Folder containing subbasin_0/1/2_discharge_prediction.csv')
    ap.add_argument('--reach-file', required=True, help='CSV with rivid, length_km or length_m, and slope')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--q-method', choices=['q2yr','mean'], default='q2yr')
    ap.add_argument('--x-method', choices=['lin','mc'], default='lin')
    ap.add_argument('--n', type=float, default=N_MANNING)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    d = {b: load_prediction(args.pred_dir, b).rename(columns={'discharge_m3s': f'q{b}'}) for b in (0,1,2)}
    m = d[0]
    for b in (1,2): m = m.merge(d[b], on='date', how='inner')
    m = m.sort_values('date').set_index('date')
    qseries = {1:m.q0, 2:m.q1, 3:m.q0 + m.q1 + m.q2}
    qref = {}
    years = {}
    for r, s in qseries.items():
        qref[r] = float(s.mean()) if args.q_method == 'mean' else q2yr(s)
        years[r] = int(s.index.year.nunique())

    r = pd.read_csv(args.reach_file)
    if 'length_m' not in r.columns:
        if 'length_km' not in r.columns: raise ValueError('reach file needs length_m or length_km')
        r['length_m'] = r['length_km'] * 1000.0
    if not {'rivid','slope'}.issubset(r.columns): raise ValueError('reach file needs rivid and slope')
    r['rivid'] = r.rivid.astype(int); r = r.sort_values('rivid').copy()
    if set(r.rivid) != {1,2,3}: raise ValueError('Expected rivid values 1, 2, 3')
    if (r.slope <= 0).any(): raise ValueError('Use positive decimal slopes, e.g. 0.001, not 0.1 percent')

    r['Q_ref_m3s'] = r.rivid.map(qref); r['annual_max_years'] = r.rivid.map(years)
    r['width_m'] = 7.2 * r.Q_ref_m3s**0.50
    r['depth_m'] = 0.27 * r.Q_ref_m3s**0.30
    r['hydraulic_radius_m'] = r.width_m*r.depth_m/(r.width_m + 2*r.depth_m)
    r['velocity_mps'] = r.hydraulic_radius_m**(2/3) * np.sqrt(r.slope) / args.n
    r['celerity_mps'] = BETA * r.velocity_mps
    r['K_seconds'] = r.length_m / r.celerity_mps
    r['X_lin'] = 0.3
    r['X_MC_raw'] = 0.5*(1 - r.Q_ref_m3s/(r.width_m*r.slope*r.celerity_mps*r.length_m))
    r['X_MC_clipped'] = r.X_MC_raw.clip(0, 0.5)
    r['X_selected'] = r.X_lin if args.x_method == 'lin' else r.X_MC_clipped

    cols = ['rivid','length_m','slope','Q_ref_m3s','annual_max_years','width_m','depth_m','hydraulic_radius_m','velocity_mps','celerity_mps','K_seconds','X_lin','X_MC_raw','X_MC_clipped','X_selected']
    r[cols].to_csv(out/'K_X_calculation_results.csv', index=False)
    r[['rivid','K_seconds']].to_csv(out/'k.csv', index=False, header=False)
    r[['rivid','X_selected']].to_csv(out/'x.csv', index=False, header=False)
    print(r[cols].to_string(index=False))
    print(f'Wrote results, k.csv, and x.csv to {out}')

if __name__ == '__main__': main()

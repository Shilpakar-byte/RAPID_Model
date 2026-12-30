#!/usr/bin/env python3
"""
Runs the already-trained whole-catchment LSTM against each subbasin's own
forcing data, producing a daily discharge estimate per subbasin -- the real
values that replace qlat_template.nc's placeholder random inflow.

Pipeline position: run this AFTER preprocessing_catchment_reach.py,
surface_pressure_training_reach.py, and preprocessing_subbasin_forcing.py.

For each subbasin:
  1. Scale its forcing with the SAME input_scaler fit during training (never
     re-fit a new one -- that would break the relationship the model learned).
  2. Slide a sequence_length-day window across the record, exactly like
     step8_create_sequences_split did, to get one prediction per target date.
  3. Run the trained model on those windows -> raw scaled output.
  4. Denormalize: undo the 0-1 scaling, then multiply by THIS subbasin's own
     (area x mean precipitation) -- not the training catchment's -- to get a
     physical discharge estimate (m3/s).
"""
import os
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """Must match the architecture used in surface_pressure_training_reach.py exactly,
    including defaults (hidden_size=64, num_layers=2, dropout=0.2), or the saved
    state_dict won't load."""
    def __init__(self, input_size, output_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                             dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_last = self.dropout(lstm_out[:, -1, :])
        return self.fc(lstm_last)


def run_inference_for_subbasin(forcing_csv_path, subbasin_area_km2, input_scaler, scaler_y,
                                model, sequence_length, forecast_horizon, feature_cols, device):
    """Returns a DataFrame with columns: date, discharge_m3s -- one row per
    day the model could produce a prediction for (i.e. every day with at
    least sequence_length days of forcing history before it).

    IMPORTANT: each prediction's date is forecast_horizon days AFTER the
    input window's last day -- matching EXACTLY how training labeled its
    targets in step8_create_sequences_split (y_seq_dates[-1], the date
    forecast_horizon days beyond the window). Labeling with the window's own
    last day (as an earlier version of this script did) silently misdates
    every prediction by 45 days, corrupting every downstream comparison
    against real dates (qlat timing, gauge validation, everything)."""
    df = pd.read_csv(forcing_csv_path, parse_dates=["valid_time"]).sort_values("valid_time").reset_index(drop=True)

    # Scale with the training-fit scaler -- same columns, same order as training
    X_data = df[feature_cols].values
    X_scaled = input_scaler.transform(X_data)
    dates = pd.to_datetime(df["valid_time"].values)

    X_windows, target_dates = [], []
    for i in range(len(df) - sequence_length + 1):
        window = X_scaled[i:i + sequence_length]
        if not np.isnan(window).any():
            X_windows.append(window)
            # CORRECTED: target date = window's last day + forecast_horizon days,
            # via explicit date arithmetic (not array indexing) so this stays
            # correct even if the forcing record has gaps elsewhere.
            window_end_date = dates[i + sequence_length - 1]
            target_date = window_end_date + pd.Timedelta(days=forecast_horizon)
            target_dates.append(target_date)

    if not X_windows:
        raise ValueError(
            f"No valid {sequence_length}-day windows found in {forcing_csv_path}. "
            "Check the forcing record is long enough and has no large gaps."
        )

    X_windows = np.array(X_windows)
    X_tensor = torch.FloatTensor(X_windows).to(device)

    model.eval()
    with torch.no_grad():
        raw_scaled_pred = model(X_tensor).cpu().numpy().flatten()

    # Denormalize: undo 0-1 scaling -> Discharge_norm units
    discharge_norm = scaler_y.inverse_transform(raw_scaled_pred.reshape(-1, 1)).flatten()

    # This subbasin's OWN denominator, not the training catchment's
    subbasin_mean_precip = float(df["tp"].mean())
    subbasin_denominator = subbasin_area_km2 * subbasin_mean_precip + 1e-8
    discharge_m3s = np.clip(discharge_norm * subbasin_denominator, a_min=0, a_max=None)

    return pd.DataFrame({"date": target_dates, "discharge_m3s": discharge_m3s})


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = {
        "training_base_dir": r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM",
        "sequence_length": 365,
        "forecast_horizon": 45,
        "subbasin_point_dir": r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\processed\subbasin_point",
        # basinid -> area_sqkm, matching UM_Basin_1.csv / catchment_UM_sub.geojson
        "subbasins": {
            0: 52.080105,  # Subbasin-1
            1: 6.407527,   # Subbasin-2
            2: 8.741572,   # Subbasin-3
        },
        "output_dir": r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\predictions",
    }

    feature_cols = ["t2m", "u10", "v10", "tp", "q", "swvl1"]
    seq_len = config["sequence_length"]
    horizon = config["forecast_horizon"]
    base = config["training_base_dir"]

    input_scaler = joblib.load(os.path.join(base, f"input_scaler_{seq_len}day_{horizon}ahead.pkl"))
    scaler_y = joblib.load(os.path.join(base, f"discharge_scaler_{seq_len}day_{horizon}ahead.pkl"))

    model = LSTMModel(input_size=len(feature_cols)).to(device)
    checkpoint = torch.load(os.path.join(base, "models", f"LSTM_{horizon}day.pt"), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"✅ Loaded trained model (val_loss={checkpoint.get('val_loss', 'n/a')})")

    os.makedirs(config["output_dir"], exist_ok=True)

    for basinid, area_km2 in config["subbasins"].items():
        forcing_path = os.path.join(config["subbasin_point_dir"], f"subbasin_{basinid}",
                                     f"subbasin_{basinid}_forcing.csv")
        print(f"\nRunning inference for basinid={basinid} (area={area_km2:.2f} km2)...")
        result_df = run_inference_for_subbasin(
            forcing_csv_path=forcing_path,
            subbasin_area_km2=area_km2,
            input_scaler=input_scaler,
            scaler_y=scaler_y,
            model=model,
            sequence_length=seq_len,
            forecast_horizon=horizon,
            feature_cols=feature_cols,
            device=device,
        )
        out_path = os.path.join(config["output_dir"], f"subbasin_{basinid}_discharge_prediction.csv")
        result_df.to_csv(out_path, index=False)
        print(f"✅ basinid={basinid}: {len(result_df)} daily predictions saved to {out_path}")
        print(f"   mean={result_df['discharge_m3s'].mean():.4f} m3/s, "
              f"max={result_df['discharge_m3s'].max():.4f} m3/s")

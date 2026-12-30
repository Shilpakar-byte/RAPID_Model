#!/usr/bin/env python3
"""
Converts a subbasin's normalized-runoff prediction (raw LSTM output, still in
the trained model's 0-1 scaled space) back into a physical discharge estimate
(m3/s) for that specific subbasin.

Key point: this needs NO discharge observation for the subbasin. It only
needs:
  1. scaler_y      -- the SAME output scaler saved during training (fit on
                       the gauge catchment's Discharge_norm), used to undo the
                       0-1 scaling only.
  2. subbasin_area_km2      -- this subbasin's own drainage area.
  3. subbasin_mean_precip   -- this subbasin's own mean precipitation, computed
                       from ITS OWN extracted forcing series (not the training
                       catchment's constant) -- different subbasins can have
                       different rainfall climatology even within one basin.
"""
import numpy as np
import pandas as pd
import joblib


def denormalize_subbasin_prediction(model_output_scaled, subbasin_area_km2, subbasin_forcing_df, scaler_y_path):
    """
    Args:
        model_output_scaled (np.ndarray): raw LSTM output for this subbasin,
            shape (n_samples,) or (n_samples, forecast_horizon) -- still in the
            0-1 scaled space the model was trained to produce.
        subbasin_area_km2 (float): this subbasin's drainage area.
        subbasin_forcing_df (pd.DataFrame): this subbasin's own merged forcing
            table (output of merge_subbasin_forcing()), must have a 'tp' column.
        scaler_y_path (str): path to the discharge_scaler_*.pkl saved during
            training (the SAME one used for the gauge catchment -- do not
            re-fit a new scaler here).

    Returns:
        np.ndarray: estimated physical discharge (m3/s) for this subbasin,
        same shape as model_output_scaled.
    """
    scaler_y = joblib.load(scaler_y_path)

    # Step 1: undo the 0-1 MinMax scaling -> gives back Discharge_norm units
    # (the same dimensionless "runoff per unit area per unit rainfall" scale
    # the model was trained on)
    orig_shape = model_output_scaled.shape
    discharge_norm = scaler_y.inverse_transform(
        model_output_scaled.reshape(-1, 1)
    ).reshape(orig_shape)

    # Step 2: this subbasin's own denominator -- NOT the training catchment's.
    # Different subbasins can have different rainfall, so this must be
    # computed fresh from each subbasin's own forcing series.
    subbasin_mean_precip = float(subbasin_forcing_df["tp"].mean())
    subbasin_denominator = subbasin_area_km2 * subbasin_mean_precip + 1e-8

    # Step 3: convert back to physical discharge (m3/s) for this subbasin
    discharge_estimate = discharge_norm * subbasin_denominator
    discharge_estimate = np.clip(discharge_estimate, a_min=0, a_max=None)

    return discharge_estimate


if __name__ == "__main__":
    # Example usage once you have model predictions for a subbasin
    example_scaler_y_path = r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\discharge_scaler_365day_45ahead.pkl"
    example_forcing_path = r"C:\Users\Dell\SDAP\Runoff\UpperMailung\UpperMailung_discharge_input_scripts\processed\subbasin_point\subbasin_0\subbasin_0_forcing.csv"

    subbasin_forcing = pd.read_csv(example_forcing_path, parse_dates=["valid_time"])

    # Placeholder: replace with real model.predict() output for this subbasin
    example_model_output_scaled = np.array([0.31, 0.28, 0.35])

    result = denormalize_subbasin_prediction(
        model_output_scaled=example_model_output_scaled,
        subbasin_area_km2=52.08,  # Subbasin-1's area from UM_Basin_1.csv
        subbasin_forcing_df=subbasin_forcing,
        scaler_y_path=example_scaler_y_path,
    )
    print("Estimated discharge (m3/s) for this subbasin:", result)

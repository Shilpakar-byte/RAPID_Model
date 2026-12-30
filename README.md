# LSTM–RAPID Runoff Forecasting

A hybrid hydrological modelling workflow integrating Long Short-Term Memory (LSTM) neural networks with RAPID river routing to simulate streamflow in the Upper Mailung catchment, Nepal.

## Project Overview

The project combines deep learning-based runoff prediction with physically based river routing to investigate streamflow forecasting in a data-constrained Himalayan catchment.

## Methodology

1. **Data preprocessing:** Process ERA5-Land meteorological and land-surface datasets.
2. **LSTM modelling:** Train a two-layer LSTM model using historical meteorological and hydrological data.
3. **Runoff prediction:** Generate discharge predictions for individual subbasins.
4. **QLAT preparation:** Convert subbasin predictions into RAPID-compatible lateral inflows.
5. **River routing:** Route generated inflows through the river network using RAPID.
6. **Evaluation:** Compare simulated outlet discharge against observed streamflow.

## Model Configuration

- **Study area:** Upper Mailung catchment, Nepal (67.23 km²).
- **Input variables:** Temperature, wind components, precipitation, specific humidity, and soil moisture.
- **Model architecture:** Two-layer LSTM.
- **Input sequence:** 365 days.
- **Forecast horizon:** 45 days.
- **Routing model:** RAPID with chunked simulations and routing-state continuity.

## Repository Structure

- `scripts/` – Data preprocessing, model inference, QLAT preparation, and RAPID routing utilities.
- `UM/results/` – Prediction outputs, evaluation datasets, and visualizations.
- `UM/*.pkl` – Saved data-scaling parameters.

## Requirements and Reproducibility

Raw meteorological datasets, catchment boundaries, river-network inputs, and observed discharge data are not included.

Some scripts currently contain machine-specific file paths and require configuration changes before execution in another environment.

## Research Objective

To explore the integration of deep learning-based runoff prediction and physically based river routing for improved streamflow forecasting in data-constrained catchments.

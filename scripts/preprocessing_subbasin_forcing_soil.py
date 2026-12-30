#!/usr/bin/env python3
"""
Per-subbasin forcing extraction for reach-level inflow generation.

This is the INFERENCE-side counterpart to preprocessing_catchment_reach.py.
That script prepares whole-catchment data to TRAIN the LSTM (needs discharge,
only available at your one gauge). This script prepares per-subbasin weather
data to RUN the already-trained LSTM on subbasins that have no gauge at all --
producing the runoff predictions that become qlat.nc for RAPID.

Reuses the daily, catchment-masked NetCDFs already produced by Step 3 of the
main preprocessing pipeline (processed/daily/*.nc) -- since the whole
catchment is a superset of every subbasin, there's no need to redo the raw
NetCDF unzip/interpolate/daily-aggregation steps. Only the spatial-weighting
step runs again, once per subbasin polygon instead of once for the whole
catchment.
"""
import os
import xarray as xr
import pandas as pd
import numpy as np
import geopandas as gpd
from glob import glob
from shapely.geometry import box


def calculate_cell_weights(polygon, lats, lons):
    """Same logic as the main preprocessor's method, factored out so it can
    be reused per-subbasin without needing a whole-catchment class instance."""
    lat_res = abs(float(lats[1] - lats[0])) if len(lats) > 1 else 0.1
    lon_res = abs(float(lons[1] - lons[0])) if len(lons) > 1 else 0.1

    weights = np.zeros((len(lats), len(lons)))
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            cell = box(
                float(lon) - lon_res/2, float(lat) - lat_res/2,
                float(lon) + lon_res/2, float(lat) + lat_res/2
            )
            if cell.intersects(polygon):
                weights[i, j] = cell.intersection(polygon).area

    total_weight = weights.sum()
    if total_weight > 0:
        weights = weights / total_weight
    return weights


class SubbasinForcingExtractor:
    def __init__(self, base_dir, subbasin_geojson_path):
        """
        Args:
            base_dir (str): Same base_dir used by the main preprocessing
                pipeline -- this reads from base_dir/processed/daily/*.nc,
                which must already exist (run the main pipeline's Steps 1-3 first).
            subbasin_geojson_path (str): Path to the subbasin GeoJSON, with one
                feature per subbasin and a 'basinid' property on each (matching
                the reach IDs used in rapid_connect.csv, i.e. linkno-based IDs
                before the +1 shift applied when building RAPID's files).
        """
        self.base_dir = base_dir
        self.daily_dir = os.path.join(base_dir, "processed", "daily")
        self.subbasin_point_dir = os.path.join(base_dir, "processed", "subbasin_point")
        os.makedirs(self.subbasin_point_dir, exist_ok=True)

        self.subbasin_gdf = gpd.read_file(subbasin_geojson_path)
        print(f"✅ Loaded {len(self.subbasin_gdf)} subbasins from: {subbasin_geojson_path}")
        for _, row in self.subbasin_gdf.iterrows():
            print(f"   basinid={row['basinid']}  name={row['name']}  area={row['area_sqkm']:.2f} km2")

    def extract_subbasin_point_series(self):
        """
        Step A: For every subbasin, for every daily NetCDF variable file,
        compute the area-weighted spatial average -- same math as the main
        pipeline's step4_extract_point_data, just run once per subbasin
        polygon instead of once for the whole catchment.
        """
        print("=" * 50)
        print("EXTRACTING PER-SUBBASIN WEIGHTED POINT SERIES")
        print("=" * 50)

        daily_files = [f for f in os.listdir(self.daily_dir) if f.endswith(".nc")]
        if not daily_files:
            raise FileNotFoundError(
                f"No daily NetCDF files found in {self.daily_dir}. "
                "Run the main preprocessing pipeline's Steps 1-3 first."
            )

        for _, subbasin in self.subbasin_gdf.iterrows():
            basinid = int(subbasin["basinid"])
            polygon = subbasin.geometry
            out_dir = os.path.join(self.subbasin_point_dir, f"subbasin_{basinid}")
            os.makedirs(out_dir, exist_ok=True)

            for file in daily_files:
                var_name = file.replace("_daily.nc", "")
                output_csv = os.path.join(out_dir, f"{var_name}.csv")
                if os.path.exists(output_csv):
                    continue

                input_path = os.path.join(self.daily_dir, file)
                ds = xr.open_dataset(input_path)
                lats = ds.latitude.values
                lons = ds.longitude.values

                weights = calculate_cell_weights(polygon, lats, lons)
                if weights.sum() == 0:
                    print(f"   ⚠️  basinid={basinid}, {var_name}: zero overlap with any grid cell "
                          f"(subbasin likely smaller than the ERA5 grid resolution) -- "
                          f"falling back to nearest single grid cell to the centroid.")
                    # Fallback: nearest-cell extraction when the subbasin polygon
                    # is too small to register any area-overlap with the ERA5 grid.
                    cen_lat, cen_lon = subbasin["latitude"], subbasin["longitude"]
                    i_near = int(np.argmin(np.abs(lats - cen_lat)))
                    j_near = int(np.argmin(np.abs(lons - cen_lon)))
                    weights = np.zeros((len(lats), len(lons)))
                    weights[i_near, j_near] = 1.0

                weights_da = xr.DataArray(weights, coords={'latitude': lats, 'longitude': lons},
                                           dims=['latitude', 'longitude'])

                aggregated_data = {}
                for var in ds.data_vars:
                    aggregated_data[var] = (ds[var] * weights_da).sum(dim=['latitude', 'longitude'])

                ds_agg = xr.Dataset(aggregated_data)
                df = ds_agg.to_dataframe().reset_index()
                df.to_csv(output_csv, index=False)

            print(f"✅ basinid={basinid}: extracted weighted series for {len(daily_files)} variable files")

    def merge_subbasin_forcing(self):
        """
        Step B: For each subbasin, merge its surface + pressure variable files
        into one weather table -- same structure as the main pipeline's
        merged_input_data.csv, but WITHOUT any discharge join (subbasins have
        no gauge). This is the file the trained LSTM will be run against.
        """
        print("=" * 50)
        print("MERGING PER-SUBBASIN FORCING VARIABLES")
        print("=" * 50)

        merged_paths = {}
        for _, subbasin in self.subbasin_gdf.iterrows():
            basinid = int(subbasin["basinid"])
            point_dir = os.path.join(self.subbasin_point_dir, f"subbasin_{basinid}")

            # CHANGED: same fix as the main script's step5 -- exclude soil files
            # from the land glob (both start with "era5_land_"), and merge swvl1
            # in from the dedicated soil moisture product instead of expecting
            # it inside the surface files.
            all_land_files = glob(os.path.join(point_dir, "era5_land_*.csv"))
            land_files = sorted([f for f in all_land_files if "era5_land_soil" not in os.path.basename(f)])
            soil_files = sorted([f for f in all_land_files if "era5_land_soil" in os.path.basename(f)])
            q_files = sorted(glob(os.path.join(point_dir, "era5_q925_*.csv")))

            land_dfs = [pd.read_csv(f, parse_dates=["valid_time"])[["valid_time", "t2m", "u10", "v10", "tp"]]
                        for f in land_files]
            df_land = pd.concat(land_dfs).sort_values("valid_time").reset_index(drop=True)

            q_dfs = [pd.read_csv(f, parse_dates=["valid_time"])[["valid_time", "q"]] for f in q_files]
            df_q = pd.concat(q_dfs).sort_values("valid_time").reset_index(drop=True)

            if not soil_files:
                raise FileNotFoundError(
                    f"No era5_land_soil_*.csv found for basinid={basinid}. "
                    "Make sure extract_subbasin_point_series() ran against a daily/ "
                    "folder that includes the processed soil moisture files."
                )
            soil_dfs = [pd.read_csv(f, parse_dates=["valid_time"])[["valid_time", "swvl1"]] for f in soil_files]
            df_soil = pd.concat(soil_dfs).sort_values("valid_time").reset_index(drop=True)

            merged = pd.merge(df_land, df_q, on="valid_time", how="inner")
            merged = pd.merge(merged, df_soil, on="valid_time", how="inner")
            out_path = os.path.join(point_dir, f"subbasin_{basinid}_forcing.csv")
            merged.to_csv(out_path, index=False)
            merged_paths[basinid] = out_path
            print(f"✅ basinid={basinid}: merged forcing saved to {out_path} ({len(merged)} days)")

        return merged_paths


if __name__ == "__main__":
    config = {
        "base_dir": r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM",
        "subbasin_geojson": r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM\catchment_UM_sub.geojson",
    }

    extractor = SubbasinForcingExtractor(
        base_dir=config["base_dir"],
        subbasin_geojson_path=config["subbasin_geojson"],
    )
    extractor.extract_subbasin_point_series()
    merged_paths = extractor.merge_subbasin_forcing()
    print("\nPer-subbasin forcing files ready:")
    for basinid, path in merged_paths.items():
        print(f"  basinid={basinid}: {path}")

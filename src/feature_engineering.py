"""Feature engineering utilities for Jamun IoT sensor data."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


PAPER_SENSOR_FEATURES: List[str] = [
    "Ambient_Temperature",
    "Ambient_Humidity",
    "Leaf_Wetness_Duration",
    "Soil_Temperature",
    "Soil_Moisture",
]


def engineer_sensor_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Create domain-grounded microclimate and data-quality indicator features.

    Note: The primary paper architecture uses strictly the 5 raw physical features
    (PAPER_SENSOR_FEATURES). These engineered features are used in a controlled ablation
    study to evaluate whether domain interaction terms improve sensor-only classification.
    """
    fe = df.copy()
    at = fe["Ambient_Temperature"].astype(float)
    ah = fe["Ambient_Humidity"].clip(lower=0.0, upper=100.0).astype(float)
    st = fe["Soil_Temperature"].astype(float)

    # Saturation vapor pressure (Tetens equation, kPa) and Vapor Pressure Deficit (VPD)
    es = 0.6108 * np.exp((17.27 * at) / (at + 237.3))
    ea = es * (ah / 100.0)
    fe["VPD_kPa"] = es - ea

    # Air-soil thermal gradient and moisture interaction
    fe["Temp_Gradient"] = at - st
    fe["Humidity_LWD_Interaction"] = ah * np.log1p(fe["Leaf_Wetness_Duration"].clip(lower=0.0))

    # Sensor-health flags for known anomalies in hybrid_17_vwc_inf_zero.csv
    fe["SM_Sensor_Valid"] = (fe["Soil_Moisture_Sensor"] > 0.0).astype(np.float32)

    # Cyclical hour encoding
    hours = fe["Hours"].astype(float)
    fe["Hour_Sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    fe["Hour_Cos"] = np.cos(2.0 * np.pi * hours / 24.0)

    engineered_cols = PAPER_SENSOR_FEATURES + [
        "VPD_kPa",
        "Temp_Gradient",
        "Humidity_LWD_Interaction",
        "SM_Sensor_Valid",
        "Hour_Sin",
        "Hour_Cos",
    ]
    return fe, engineered_cols


def create_irrigation_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reproduce the auxiliary irrigation-scheduling targets explored in 01_EDA_Plant_Disease.ipynb.
    """
    out = df.copy()
    valid_sm = out.loc[out["Soil_Moisture_Sensor"] > 0, "Soil_Moisture"]
    q25 = float(valid_sm.quantile(0.25)) if len(valid_sm) > 0 else float(out["Soil_Moisture"].quantile(0.25))
    out["irrigation_needed_domain"] = (out["Soil_Moisture"] < 30.0).astype(int)
    out["irrigation_needed_quantile"] = (out["Soil_Moisture"] < q25).astype(int)
    return out

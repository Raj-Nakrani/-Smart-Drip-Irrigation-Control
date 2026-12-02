"""Sensor validation module for Soil_Moisture irrigation safety."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SensorValidationResult:
    """Structured result of validating a single soil moisture observation."""

    is_valid: bool
    status_code: str
    soil_moisture: Optional[float]
    raw_sensor: Optional[float]
    timestamp: Optional[pd.Timestamp]
    warning: Optional[str] = None


class SensorValidator:
    """
    Validates timestamp and Soil_Moisture observations prior to irrigation control.

    Rejects missing/NaN/Inf values, disconnected sensors (raw count <= 0),
    known synthetic artifacts (91.109284%), and physically impossible VWC values
    so disconnected sensors are never misclassified as dry soil.
    """

    def __init__(
        self,
        valid_vwc_min: float = 0.0,
        valid_vwc_max: float = 60.0,
        reject_zero_raw_sensor: bool = True,
        synthetic_artifact_value: float = 91.10928364,
        synthetic_artifact_tol: float = 1e-3,
        check_auxiliary_humidity: bool = False,
        ambient_humidity_min: float = 0.0,
        ambient_humidity_max: float = 100.0,
    ) -> None:
        if valid_vwc_min >= valid_vwc_max:
            raise ValueError("valid_vwc_min must be strictly less than valid_vwc_max.")
        self.valid_vwc_min = float(valid_vwc_min)
        self.valid_vwc_max = float(valid_vwc_max)
        self.reject_zero_raw_sensor = bool(reject_zero_raw_sensor)
        self.synthetic_artifact_value = float(synthetic_artifact_value)
        self.synthetic_artifact_tol = float(synthetic_artifact_tol)
        self.check_auxiliary_humidity = bool(check_auxiliary_humidity)
        self.ambient_humidity_min = float(ambient_humidity_min)
        self.ambient_humidity_max = float(ambient_humidity_max)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "SensorValidator":
        """Instantiate SensorValidator from parsed irrigation_config.yaml."""
        val_cfg = cfg.get("irrigation", {}).get("sensor_validation_settings", {})
        return cls(
            valid_vwc_min=float(val_cfg.get("valid_vwc_min", 0.0)),
            valid_vwc_max=float(val_cfg.get("valid_vwc_max", 60.0)),
            reject_zero_raw_sensor=bool(val_cfg.get("reject_zero_raw_sensor", True)),
            synthetic_artifact_value=float(val_cfg.get("synthetic_artifact_value", 91.10928364)),
            synthetic_artifact_tol=float(val_cfg.get("synthetic_artifact_tol", 1e-3)),
            check_auxiliary_humidity=bool(val_cfg.get("check_auxiliary_humidity", False)),
            ambient_humidity_min=float(val_cfg.get("ambient_humidity_min", 0.0)),
            ambient_humidity_max=float(val_cfg.get("ambient_humidity_max", 100.0)),
        )

    @staticmethod
    def _to_finite_float(value: Any) -> Optional[float]:
        if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
            return None
        try:
            fval = float(value)
        except (TypeError, ValueError):
            return None
        if math.isnan(fval) or math.isinf(fval):
            return None
        return fval

    def validate(
        self,
        soil_moisture: Any,
        raw_sensor: Any = None,
        timestamp: Any = None,
        ambient_humidity: Any = None,
    ) -> SensorValidationResult:
        """Validate a single sensor observation without mutating invalid values."""
        parsed_ts: Optional[pd.Timestamp] = None
        if timestamp is not None:
            try:
                parsed_ts = pd.to_datetime(timestamp)
                if pd.isna(parsed_ts):
                    return SensorValidationResult(
                        is_valid=False,
                        status_code="SENSOR_FAULT_INVALID_TIMESTAMP",
                        soil_moisture=None,
                        raw_sensor=self._to_finite_float(raw_sensor),
                        timestamp=None,
                        warning="Invalid or missing DateTime timestamp.",
                    )
            except Exception:
                return SensorValidationResult(
                    is_valid=False,
                    status_code="SENSOR_FAULT_INVALID_TIMESTAMP",
                    soil_moisture=None,
                    raw_sensor=self._to_finite_float(raw_sensor),
                    timestamp=None,
                    warning=f"Unparseable timestamp: {timestamp!r}",
                )

        sm_val = self._to_finite_float(soil_moisture)
        if sm_val is None:
            return SensorValidationResult(
                is_valid=False,
                status_code="SENSOR_FAULT_NAN_OR_INF",
                soil_moisture=None,
                raw_sensor=self._to_finite_float(raw_sensor),
                timestamp=parsed_ts,
                warning="Soil_Moisture is missing, NaN, or infinite.",
            )

        raw_val = self._to_finite_float(raw_sensor) if raw_sensor is not None else None
        if raw_sensor is not None and raw_val is None:
            return SensorValidationResult(
                is_valid=False,
                status_code="SENSOR_FAULT_RAW_NAN_OR_INF",
                soil_moisture=sm_val,
                raw_sensor=None,
                timestamp=parsed_ts,
                warning="Soil_Moisture_Sensor raw signal is NaN or infinite.",
            )

        if self.reject_zero_raw_sensor and raw_val is not None and raw_val <= 0.0:
            return SensorValidationResult(
                is_valid=False,
                status_code="SENSOR_FAULT_DISCONNECTED",
                soil_moisture=sm_val,
                raw_sensor=raw_val,
                timestamp=parsed_ts,
                warning=f"Raw soil sensor is <= 0 ({raw_val}); probe disconnected / INF->0 fault.",
            )

        if np.isclose(sm_val, self.synthetic_artifact_value, atol=self.synthetic_artifact_tol):
            return SensorValidationResult(
                is_valid=False,
                status_code="SENSOR_FAULT_SYNTHETIC_ARTIFACT",
                soil_moisture=sm_val,
                raw_sensor=raw_val,
                timestamp=parsed_ts,
                warning=f"Soil_Moisture equals synthetic disconnection artifact ({sm_val:.6f}%).",
            )

        if sm_val < self.valid_vwc_min or sm_val > self.valid_vwc_max:
            return SensorValidationResult(
                is_valid=False,
                status_code="SENSOR_FAULT_OUT_OF_RANGE",
                soil_moisture=sm_val,
                raw_sensor=raw_val,
                timestamp=parsed_ts,
                warning=(
                    f"Soil_Moisture ({sm_val:.2f}%) outside valid physical bounds "
                    f"[{self.valid_vwc_min:.1f}%, {self.valid_vwc_max:.1f}%]."
                ),
            )

        if self.check_auxiliary_humidity and ambient_humidity is not None:
            hum_val = self._to_finite_float(ambient_humidity)
            if hum_val is None or hum_val < self.ambient_humidity_min or hum_val > self.ambient_humidity_max:
                return SensorValidationResult(
                    is_valid=False,
                    status_code="SENSOR_FAULT_HUMIDITY_INVALID",
                    soil_moisture=sm_val,
                    raw_sensor=raw_val,
                    timestamp=parsed_ts,
                    warning=f"Ambient_Humidity ({ambient_humidity}) outside [{self.ambient_humidity_min}, {self.ambient_humidity_max}].",
                )

        return SensorValidationResult(
            is_valid=True,
            status_code="VALID",
            soil_moisture=sm_val,
            raw_sensor=raw_val,
            timestamp=parsed_ts,
            warning=None,
        )

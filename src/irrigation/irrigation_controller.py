"""
Stateful Mean-to-Maximum Soil Moisture Irrigation Controller.

Implements purely Soil_Moisture-driven hysteresis control:
- Let M = mean_threshold, X = max_threshold (with M < X), S(t) = current soil moisture.
- If sensor reading is invalid: force PUMP OFF and emit SENSOR_FAULT.
- If S(t) <= M: PUMP ON.
- If S(t) >= X: PUMP OFF.
- If M < S(t) < X: Maintain previous pump state P(t-1).

Completely independent of leaf disease predictions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .sensor_validator import SensorValidationResult


class PumpState(str, Enum):
    ON = "ON"
    OFF = "OFF"


class ControlDecisionStatus(str, Enum):
    PUMP_ON = "PUMP_ON"
    PUMP_OFF = "PUMP_OFF"
    MAINTAIN_ON = "MAINTAIN_ON"
    MAINTAIN_OFF = "MAINTAIN_OFF"
    SENSOR_FAULT = "SENSOR_FAULT"


@dataclass(frozen=True)
class IrrigationDecision:
    """Output emitted by MeanMaxIrrigationController for a single step."""

    pump_state: PumpState
    status: ControlDecisionStatus
    transitioned: bool
    soil_moisture: Optional[float]
    is_valid: bool
    reason: str
    soil_condition: str


def load_irrigation_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML irrigation config and validate threshold ordering strictly."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    irrig = cfg.get("irrigation", {})
    if "mean_threshold" not in irrig or "max_threshold" not in irrig:
        raise KeyError("Configuration must define both 'mean_threshold' and 'max_threshold'.")

    mean_th = float(irrig["mean_threshold"])
    max_th = float(irrig["max_threshold"])
    if not (mean_th < max_th):
        raise ValueError(
            f"Invalid threshold configuration: mean_threshold ({mean_th}) must be strictly "
            f"less than max_threshold ({max_th}). Never swap thresholds automatically."
        )
    return cfg


class MeanMaxIrrigationController:
    """Stateful threshold hysteresis controller based on Mean (M) and Maximum (X) VWC."""

    def __init__(self, mean_threshold: float, max_threshold: float) -> None:
        mean_val = float(mean_threshold)
        max_val = float(max_threshold)
        if not (mean_val < max_val):
            raise ValueError(
                f"Invalid thresholds: mean_threshold ({mean_val}) must be strictly "
                f"less than max_threshold ({max_val})."
            )
        self.mean_threshold = mean_val
        self.max_threshold = max_val
        self.current_pump_state: PumpState = PumpState.OFF

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "MeanMaxIrrigationController":
        irrig = cfg.get("irrigation", {})
        return cls(
            mean_threshold=float(irrig["mean_threshold"]),
            max_threshold=float(irrig["max_threshold"]),
        )

    def reset(self) -> None:
        """Reset stateful pump memory to fail-safe OFF."""
        self.current_pump_state = PumpState.OFF

    def classify_soil_condition(
        self,
        soil_moisture: Optional[float],
        is_valid: bool,
    ) -> str:
        """Categorize soil moisture relative to M and X thresholds."""
        if not is_valid or soil_moisture is None:
            return "INVALID"
        if soil_moisture <= self.mean_threshold:
            return "AT_OR_BELOW_MEAN"
        if soil_moisture >= self.max_threshold:
            return "AT_OR_ABOVE_MAX"
        return "HYSTERESIS_BAND"

    def step(self, validation_result: SensorValidationResult) -> IrrigationDecision:
        """
        Evaluate a single validated sensor observation and update pump state.
        Maintains P(t-1) inside the hysteresis band (M < S(t) < X).
        """
        prev_state = self.current_pump_state

        if not validation_result.is_valid or validation_result.soil_moisture is None:
            self.current_pump_state = PumpState.OFF
            transitioned = prev_state != PumpState.OFF
            return IrrigationDecision(
                pump_state=PumpState.OFF,
                status=ControlDecisionStatus.SENSOR_FAULT,
                transitioned=transitioned,
                soil_moisture=validation_result.soil_moisture,
                is_valid=False,
                reason=validation_result.warning or "Invalid sensor reading; pump forced OFF.",
                soil_condition="INVALID",
            )

        sm = float(validation_result.soil_moisture)
        condition = self.classify_soil_condition(sm, is_valid=True)

        if sm <= self.mean_threshold:
            self.current_pump_state = PumpState.ON
            transitioned = prev_state != PumpState.ON
            status = ControlDecisionStatus.PUMP_ON if transitioned else ControlDecisionStatus.MAINTAIN_ON
            reason = (
                f"Soil moisture {sm:.2f}% <= Mean Threshold ({self.mean_threshold:.2f}%): "
                + ("Turning PUMP ON." if transitioned else "Keeping PUMP ON.")
            )
        elif sm >= self.max_threshold:
            self.current_pump_state = PumpState.OFF
            transitioned = prev_state != PumpState.OFF
            status = ControlDecisionStatus.PUMP_OFF if transitioned else ControlDecisionStatus.MAINTAIN_OFF
            reason = (
                f"Soil moisture {sm:.2f}% >= Maximum Threshold ({self.max_threshold:.2f}%): "
                + ("Turning PUMP OFF." if transitioned else "Keeping PUMP OFF.")
            )
        else:
            # Hysteresis zone: preserve P(t-1)
            transitioned = False
            if prev_state == PumpState.ON:
                status = ControlDecisionStatus.MAINTAIN_ON
                reason = (
                    f"Soil moisture {sm:.2f}% in hysteresis band "
                    f"({self.mean_threshold:.2f}% < S < {self.max_threshold:.2f}%): Maintaining PUMP ON."
                )
            else:
                status = ControlDecisionStatus.MAINTAIN_OFF
                reason = (
                    f"Soil moisture {sm:.2f}% in hysteresis band "
                    f"({self.mean_threshold:.2f}% < S < {self.max_threshold:.2f}%): Maintaining PUMP OFF."
                )

        return IrrigationDecision(
            pump_state=self.current_pump_state,
            status=status,
            transitioned=transitioned,
            soil_moisture=sm,
            is_valid=True,
            reason=reason,
            soil_condition=condition,
        )

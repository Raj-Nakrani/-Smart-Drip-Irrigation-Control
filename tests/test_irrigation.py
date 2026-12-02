"""Unit tests for Mean-to-Max Soil Moisture Irrigation Control (Tests 1-10)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.irrigation import (
    ControlDecisionStatus,
    HistoricalIrrigationSimulator,
    MeanMaxIrrigationController,
    PumpSimulator,
    PumpState,
    SensorValidator,
    load_irrigation_config,
)


@pytest.fixture
def validator() -> SensorValidator:
    return SensorValidator(valid_vwc_min=0.0, valid_vwc_max=60.0)


@pytest.fixture
def controller() -> MeanMaxIrrigationController:
    # Using exact configured Mean (11.69%) and Max (23.1%) thresholds
    return MeanMaxIrrigationController(mean_threshold=11.69, max_threshold=23.1)


def _step(ctrl: MeanMaxIrrigationController, val: SensorValidator, sm: float, raw: float = 2500.0):
    res = val.validate(soil_moisture=sm, raw_sensor=raw, timestamp="2023-05-01 12:00:00")
    return ctrl.step(res)


def test_1_soil_moisture_below_mean_threshold(controller, validator):
    """TEST 1: Soil moisture below mean threshold -> Pump ON."""
    dec = _step(controller, validator, sm=9.0)
    assert dec.pump_state == PumpState.ON
    assert dec.status == ControlDecisionStatus.PUMP_ON


def test_2_soil_moisture_equal_to_mean_threshold(controller, validator):
    """TEST 2: Soil moisture exactly equal to mean threshold -> Pump ON."""
    dec = _step(controller, validator, sm=11.69)
    assert dec.pump_state == PumpState.ON
    assert dec.status == ControlDecisionStatus.PUMP_ON


def test_3_soil_moisture_between_thresholds_while_pump_on(controller, validator):
    """TEST 3: Soil moisture between thresholds while pump is ON -> Pump remains ON."""
    _step(controller, validator, sm=10.0)  # Turn ON
    dec = _step(controller, validator, sm=18.0)  # Between 11.69 and 23.1
    assert dec.pump_state == PumpState.ON
    assert dec.status == ControlDecisionStatus.MAINTAIN_ON
    assert dec.transitioned is False


def test_4_soil_moisture_equal_to_max_threshold(controller, validator):
    """TEST 4: Soil moisture exactly equal to maximum threshold -> Pump OFF."""
    _step(controller, validator, sm=10.0)  # Turn ON
    dec = _step(controller, validator, sm=23.1)
    assert dec.pump_state == PumpState.OFF
    assert dec.status == ControlDecisionStatus.PUMP_OFF


def test_5_soil_moisture_above_max_threshold(controller, validator):
    """TEST 5: Soil moisture above maximum threshold -> Pump OFF."""
    _step(controller, validator, sm=10.0)  # Turn ON
    dec = _step(controller, validator, sm=35.0)
    assert dec.pump_state == PumpState.OFF
    assert dec.status == ControlDecisionStatus.PUMP_OFF


def test_6_soil_moisture_between_thresholds_while_pump_off(controller, validator):
    """TEST 6: Soil moisture between thresholds while pump is OFF -> Pump remains OFF."""
    assert controller.current_pump_state == PumpState.OFF
    dec = _step(controller, validator, sm=18.0)
    assert dec.pump_state == PumpState.OFF
    assert dec.status == ControlDecisionStatus.MAINTAIN_OFF
    assert dec.transitioned is False


def test_7_invalid_sensor_reading_forces_pump_off_and_fault(controller, validator):
    """TEST 7: Invalid sensor reading (NaN, raw=0, 91.109% artifact) -> Pump OFF & SENSOR_FAULT."""
    _step(controller, validator, sm=10.0)  # Turn ON first
    assert controller.current_pump_state == PumpState.ON

    # Disconnected probe (raw=0, synthetic 91.109284%)
    res_disc = validator.validate(soil_moisture=91.10928364, raw_sensor=0.0, timestamp="2023-05-01 12:30:00")
    dec_disc = controller.step(res_disc)
    assert dec_disc.pump_state == PumpState.OFF
    assert dec_disc.status == ControlDecisionStatus.SENSOR_FAULT
    assert dec_disc.is_valid is False

    # NaN reading
    res_nan = validator.validate(soil_moisture=float("nan"), raw_sensor=2500.0, timestamp="2023-05-01 13:00:00")
    dec_nan = controller.step(res_nan)
    assert dec_nan.pump_state == PumpState.OFF
    assert dec_nan.status == ControlDecisionStatus.SENSOR_FAULT

    # Inf reading
    res_inf = validator.validate(soil_moisture=math.inf, raw_sensor=2500.0, timestamp="2023-05-01 13:30:00")
    dec_inf = controller.step(res_inf)
    assert dec_inf.pump_state == PumpState.OFF
    assert dec_inf.status == ControlDecisionStatus.SENSOR_FAULT


def test_8_chronological_dataset_replay():
    """TEST 8: Chronological dataset replay produces exact expected state transitions."""
    cfg = {
        "irrigation": {
            "mean_threshold": 15.0,
            "max_threshold": 30.0,
            "soil_moisture_column": "Soil_Moisture",
            "raw_sensor_column": "Soil_Moisture_Sensor",
            "timestamp_column": "DateTime",
            "sensor_validation_settings": {"valid_vwc_min": 0.0, "valid_vwc_max": 60.0},
            "flow_rate_lph": 16.0,
            "simulation_settings": {"default_step_minutes": 30.0, "max_continuous_gap_minutes": 120.0},
        }
    }
    # Deliberately out-of-order rows to verify chronological sorting
    df = pd.DataFrame(
        {
            "DateTime": [
                "2023-05-01 02:30:00",  # 30.0 -> OFF
                "2023-05-01 00:00:00",  # 12.0 -> ON
                "2023-05-01 01:00:00",  # 18.0 -> ON (hysteresis)
                "2023-05-01 03:00:00",  # 25.0 -> OFF (hysteresis)
                "2023-05-01 00:30:00",  # 15.0 -> ON
                "2023-05-01 02:00:00",  # 27.0 -> ON
                "2023-05-01 03:30:00",  # 15.0 -> ON
                "2023-05-01 01:30:00",  # 22.0 -> ON
            ],
            "Soil_Moisture": [30.0, 12.0, 18.0, 25.0, 15.0, 27.0, 15.0, 22.0],
            "Soil_Moisture_Sensor": [2500.0] * 8,
        }
    )

    sim = HistoricalIrrigationSimulator(cfg)
    timeline_df, events_df, episodes_df, summary = sim.run_replay(df, save_outputs=False)

    expected_states = ["ON", "ON", "ON", "ON", "ON", "OFF", "OFF", "ON"]
    assert timeline_df["pump_state"].tolist() == expected_states
    assert summary["pump_on_events"] == 2
    assert summary["pump_off_events"] == 2
    # Episode 1 active from 00:00 to 02:30 = 150 minutes; at 16 LPH = 40.0 L
    assert episodes_df.iloc[0]["observed_active_minutes"] == pytest.approx(150.0)
    assert episodes_df.iloc[0]["estimated_water_liters_observed"] == pytest.approx(40.0)


def test_9_pump_event_logging_only_on_transitions():
    """TEST 9: Pump event logging records only genuine ON/OFF state changes."""
    pump = PumpSimulator(flow_rate_lph=None)
    t0 = pd.Timestamp("2023-05-01 10:00:00")
    t1 = pd.Timestamp("2023-05-01 10:30:00")
    t2 = pd.Timestamp("2023-05-01 11:00:00")
    t3 = pd.Timestamp("2023-05-01 11:30:00")

    # Repeated OFF while already OFF -> no log
    assert pump.apply_command(PumpState.OFF, t0, 25.0, "init off") is None
    # Transition OFF -> ON -> logged
    ev_on = pump.apply_command(PumpState.ON, t1, 14.0, "below mean")
    assert ev_on is not None and ev_on.event_type == "PUMP_ON" and ev_on.valve_state == "OPEN"
    # Repeated ON while already ON -> no duplicate event log
    assert pump.apply_command(PumpState.ON, t2, 22.0, "maintain on", step_minutes=30.0) is None
    # Transition ON -> OFF -> logged
    ev_off = pump.apply_command(PumpState.OFF, t3, 41.0, "above max", step_minutes=30.0)
    assert ev_off is not None and ev_off.event_type == "PUMP_OFF" and ev_off.valve_state == "CLOSED"

    assert len(pump.events) == 2
    assert pump.pump_on_count == 1
    assert pump.pump_off_count == 1
    assert pump.get_estimated_water_liters() is None  # flow_rate_lph not configured


def test_10_invalid_threshold_configuration_raises_error(tmp_path):
    """TEST 10: Invalid threshold configuration (mean >= max) raises clear ValueError."""
    with pytest.raises(ValueError, match="strictly less than"):
        MeanMaxIrrigationController(mean_threshold=40.0, max_threshold=18.0)

    bad_yaml = tmp_path / "bad_irrigation.yaml"
    bad_yaml.write_text(
        "irrigation:\n  mean_threshold: 35.0\n  max_threshold: 20.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid threshold configuration"):
        load_irrigation_config(bad_yaml)

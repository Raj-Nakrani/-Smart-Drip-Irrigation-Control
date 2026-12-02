"""
Hardware-independent actuator abstraction, software PumpSimulator, and future ESP32 adapter.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

from .irrigation_controller import PumpState


@dataclass(frozen=True)
class PumpTransitionEvent:
    """Represents a genuine state transition (OFF->ON or ON->OFF) or completed cycle."""

    event_type: str               # "PUMP_ON" or "PUMP_OFF"
    timestamp: pd.Timestamp
    pump_state: str               # "ON" or "OFF"
    valve_state: str              # "OPEN" or "CLOSED"
    soil_moisture: Optional[float]
    reason: str
    episode_id: int


@dataclass(frozen=True)
class IrrigationEpisode:
    """Completed ON -> OFF irrigation session with duration and optional volume."""

    episode_id: int
    start_time: pd.Timestamp
    stop_time: pd.Timestamp
    wall_clock_duration_minutes: float
    observed_active_minutes: float
    start_soil_moisture: float
    end_soil_moisture: Optional[float]
    stop_reason: str
    estimated_water_liters_observed: Optional[float]


class AbstractActuatorController(ABC):
    """Hardware-independent interface for pump & solenoid valve actuation."""

    @abstractmethod
    def apply_command(
        self,
        target_pump_state: PumpState,
        timestamp: pd.Timestamp,
        soil_moisture: Optional[float],
        reason: str,
        step_minutes: float = 0.0,
    ) -> Optional[PumpTransitionEvent]:
        """Apply desired pump/valve state and return transition event if state changed."""

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Return current pump state, valve state, and cumulative statistics."""


class PumpSimulator(AbstractActuatorController):
    """
    Software-based pump and normally-closed solenoid valve simulator.

    Logs only genuine ON <-> OFF state transitions and tracks irrigation duration
    plus optional estimated water volume when flow_rate_lph is configured.
    """

    def __init__(self, flow_rate_lph: Optional[float] = None) -> None:
        if flow_rate_lph is not None and float(flow_rate_lph) < 0:
            raise ValueError("flow_rate_lph cannot be negative.")
        self.flow_rate_lph: Optional[float] = float(flow_rate_lph) if flow_rate_lph is not None else None
        self.reset()

    def reset(self) -> None:
        self.pump_state: PumpState = PumpState.OFF
        self.valve_state: str = "CLOSED"
        self.current_episode_id: int = 0
        self.current_start_time: Optional[pd.Timestamp] = None
        self.current_start_soil_moisture: Optional[float] = None
        self.current_episode_observed_minutes: float = 0.0
        self.total_observed_active_minutes: float = 0.0
        self.total_wall_clock_active_minutes: float = 0.0
        self.pump_on_count: int = 0
        self.pump_off_count: int = 0
        self.events: List[PumpTransitionEvent] = []
        self.episodes: List[IrrigationEpisode] = []

    def apply_command(
        self,
        target_pump_state: PumpState,
        timestamp: pd.Timestamp,
        soil_moisture: Optional[float],
        reason: str,
        step_minutes: float = 0.0,
    ) -> Optional[PumpTransitionEvent]:
        """Update simulated pump/valve state; record event strictly on transitions."""
        ts = pd.to_datetime(timestamp)

        # Accumulate active interval if pump was already ON leading into this step
        if self.pump_state == PumpState.ON and step_minutes > 0:
            self.current_episode_observed_minutes += float(step_minutes)
            self.total_observed_active_minutes += float(step_minutes)

        if target_pump_state == self.pump_state:
            return None

        if target_pump_state == PumpState.ON:
            self.pump_state = PumpState.ON
            self.valve_state = "OPEN"
            self.pump_on_count += 1
            self.current_episode_id += 1
            self.current_start_time = ts
            self.current_start_soil_moisture = float(soil_moisture) if soil_moisture is not None else 0.0
            self.current_episode_observed_minutes = 0.0

            event = PumpTransitionEvent(
                event_type="PUMP_ON",
                timestamp=ts,
                pump_state="ON",
                valve_state="OPEN",
                soil_moisture=soil_moisture,
                reason=reason,
                episode_id=self.current_episode_id,
            )
            self.events.append(event)
            return event

        # Transition ON -> OFF
        self.pump_state = PumpState.OFF
        self.valve_state = "CLOSED"
        self.pump_off_count += 1

        if self.current_start_time is not None:
            wall_min = max(0.0, (ts - self.current_start_time).total_seconds() / 60.0)
            self.total_wall_clock_active_minutes += wall_min
            est_water = (
                round(self.flow_rate_lph * (self.current_episode_observed_minutes / 60.0), 3)
                if self.flow_rate_lph is not None
                else None
            )
            episode = IrrigationEpisode(
                episode_id=self.current_episode_id,
                start_time=self.current_start_time,
                stop_time=ts,
                wall_clock_duration_minutes=round(wall_min, 2),
                observed_active_minutes=round(self.current_episode_observed_minutes, 2),
                start_soil_moisture=float(self.current_start_soil_moisture or 0.0),
                end_soil_moisture=float(soil_moisture) if soil_moisture is not None else None,
                stop_reason=reason,
                estimated_water_liters_observed=est_water,
            )
            self.episodes.append(episode)

        self.current_start_time = None
        self.current_start_soil_moisture = None
        self.current_episode_observed_minutes = 0.0

        event = PumpTransitionEvent(
            event_type="PUMP_OFF",
            timestamp=ts,
            pump_state="OFF",
            valve_state="CLOSED",
            soil_moisture=soil_moisture,
            reason=reason,
            episode_id=self.current_episode_id,
        )
        self.events.append(event)
        return event

    def close_open_episode(
        self,
        timestamp: pd.Timestamp,
        soil_moisture: Optional[float],
        reason: str = "End of replay window",
    ) -> Optional[PumpTransitionEvent]:
        """Safely close an open irrigation episode at end of simulation."""
        if self.pump_state == PumpState.ON:
            return self.apply_command(
                target_pump_state=PumpState.OFF,
                timestamp=timestamp,
                soil_moisture=soil_moisture,
                reason=reason,
                step_minutes=0.0,
            )
        return None

    def get_estimated_water_liters(self) -> Optional[float]:
        if self.flow_rate_lph is None:
            return None
        return round(self.flow_rate_lph * (self.total_observed_active_minutes / 60.0), 3)

    def get_status(self) -> Dict[str, Any]:
        return {
            "simulated_hardware": True,
            "pump_state": self.pump_state.value,
            "valve_state": self.valve_state,
            "pump_on_events": self.pump_on_count,
            "pump_off_events": self.pump_off_count,
            "total_observed_active_minutes": round(self.total_observed_active_minutes, 2),
            "total_observed_active_hours": round(self.total_observed_active_minutes / 60.0, 2),
            "total_wall_clock_active_minutes": round(self.total_wall_clock_active_minutes, 2),
            "flow_rate_lph": self.flow_rate_lph,
            "estimated_water_liters": self.get_estimated_water_liters(),
        }


class ESP32HardwareController(AbstractActuatorController):
    """
    Future hardware adapter for ESP32 + Relay/MOSFET + Normally-Closed Solenoid Valve.

    Hardware Safety Design Notes:
    - Use opto-isolated relay or logic-level MOSFET with flyback diode across solenoid coil.
    - Select Normally-Closed (NC) solenoid valve so power failure defaults valve to CLOSED.
    - Hardware watchdog timer on ESP32 must shut down relay if heartbeat is lost.
    - Emergency physical kill switch wired in series with pump power supply.
    """

    def __init__(
        self,
        pump_gpio: int = 26,
        valve_gpio: int = 27,
        flow_sensor_gpio: int = 35,
    ) -> None:
        self.pump_gpio = pump_gpio
        self.valve_gpio = valve_gpio
        self.flow_sensor_gpio = flow_sensor_gpio
        self.connected = False

    def apply_command(
        self,
        target_pump_state: PumpState,
        timestamp: pd.Timestamp,
        soil_moisture: Optional[float],
        reason: str,
        step_minutes: float = 0.0,
    ) -> Optional[PumpTransitionEvent]:
        raise NotImplementedError(
            "ESP32HardwareController is a standby interface. No physical ESP32/pump hardware is connected; "
            "use PumpSimulator for historical replay and software simulation."
        )

    def get_status(self) -> Dict[str, Any]:
        return {
            "simulated_hardware": False,
            "connected": self.connected,
            "pump_gpio": self.pump_gpio,
            "valve_gpio": self.valve_gpio,
            "flow_sensor_gpio": self.flow_sensor_gpio,
            "status": "STANDBY_NO_PHYSICAL_HARDWARE",
        }

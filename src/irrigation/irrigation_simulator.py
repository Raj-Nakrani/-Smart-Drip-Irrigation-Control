"""
Chronological Historical Dataset Replay Simulator for Mean-to-Max Irrigation Control.

Processes sensor records strictly one-by-one in chronological order with zero
future look-ahead bias, no disease label coupling, and no modification of original data.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .irrigation_controller import MeanMaxIrrigationController, PumpState, load_irrigation_config
from .irrigation_logger import get_irrigation_logger
from .pump_simulator import PumpSimulator
from .sensor_validator import SensorValidator


class HistoricalIrrigationSimulator:
    """Replays historical CSV records sequentially through validator -> controller -> PumpSimulator."""

    def __init__(
        self,
        config: Dict[str, Any],
        flow_rate_lph_override: Optional[float] = None,
        log_dir: Optional[str | Path] = None,
    ) -> None:
        self.config = config
        irrig = config["irrigation"]
        sim_cfg = irrig.get("simulation_settings", {})

        self.soil_col: str = irrig.get("soil_moisture_column", "Soil_Moisture")
        self.raw_col: str = irrig.get("raw_sensor_column", "Soil_Moisture_Sensor")
        self.ts_col: str = irrig.get("timestamp_column", "DateTime")

        self.default_step_minutes: float = float(sim_cfg.get("default_step_minutes", 30.0))
        self.max_continuous_gap_minutes: float = float(sim_cfg.get("max_continuous_gap_minutes", 120.0))

        cfg_flow = irrig.get("flow_rate_lph", None)
        flow_rate = flow_rate_lph_override if flow_rate_lph_override is not None else cfg_flow

        self.validator = SensorValidator.from_config(config)
        self.controller = MeanMaxIrrigationController.from_config(config)
        self.pump_simulator = PumpSimulator(flow_rate_lph=flow_rate)
        self.logger = get_irrigation_logger(log_dir=log_dir)

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path,
        flow_rate_lph_override: Optional[float] = None,
        log_dir: Optional[str | Path] = None,
    ) -> "HistoricalIrrigationSimulator":
        cfg = load_irrigation_config(config_path)
        return cls(cfg, flow_rate_lph_override=flow_rate_lph_override, log_dir=log_dir)

    def load_and_sort_dataset(self, csv_path: str | Path) -> pd.DataFrame:
        """Load historical CSV, parse timestamps, and sort strictly chronologically."""
        df = pd.read_csv(csv_path)
        df[self.ts_col] = pd.to_datetime(df[self.ts_col], errors="coerce")
        # Preserve original row order only for ties; chronological order is strict
        df = df.sort_values(self.ts_col, kind="mergesort").reset_index(drop=True)
        return df

    def compute_dataset_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Compute summary statistics separating valid observations from sensor faults."""
        valid_flags: List[bool] = []
        fault_codes: List[Optional[str]] = []

        for _, row in df.iterrows():
            res = self.validator.validate(
                soil_moisture=row.get(self.soil_col),
                raw_sensor=row.get(self.raw_col) if self.raw_col in df.columns else None,
                timestamp=row.get(self.ts_col),
                ambient_humidity=row.get("Ambient_Humidity") if "Ambient_Humidity" in df.columns else None,
            )
            valid_flags.append(res.is_valid)
            fault_codes.append(res.status_code)

        valid_mask = pd.Series(valid_flags, index=df.index)
        valid_sm = df.loc[valid_mask, self.soil_col].astype(float)
        all_sm = df[self.soil_col].astype(float)

        return {
            "total_records": int(len(df)),
            "valid_records": int(valid_mask.sum()),
            "invalid_records": int((~valid_mask).sum()),
            "fault_breakdown": pd.Series(fault_codes)[~valid_mask].value_counts().to_dict(),
            "zero_raw_sensor_rows": int((df[self.raw_col] <= 0).sum()) if self.raw_col in df.columns else 0,
            "negative_humidity_rows": int((df["Ambient_Humidity"] < 0).sum()) if "Ambient_Humidity" in df.columns else 0,
            "valid_soil_moisture_stats": {
                "mean": float(valid_sm.mean()) if len(valid_sm) > 0 else None,
                "std": float(valid_sm.std()) if len(valid_sm) > 0 else None,
                "min": float(valid_sm.min()) if len(valid_sm) > 0 else None,
                "q25": float(valid_sm.quantile(0.25)) if len(valid_sm) > 0 else None,
                "median": float(valid_sm.median()) if len(valid_sm) > 0 else None,
                "q75": float(valid_sm.quantile(0.75)) if len(valid_sm) > 0 else None,
                "max": float(valid_sm.max()) if len(valid_sm) > 0 else None,
            },
            "raw_unfiltered_stats": {
                "mean": float(all_sm.mean()),
                "max": float(all_sm.max()),
                "min": float(all_sm.min()),
            },
            "datetime_start": str(df[self.ts_col].min()),
            "datetime_end": str(df[self.ts_col].max()),
        }

    def run_replay(
        self,
        df: pd.DataFrame,
        save_outputs: bool = False,
        project_root: Optional[str | Path] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """
        Execute sequential row-by-row replay.

        Returns:
            timeline_df: Record-level simulation log
            events_df: Genuine ON/OFF state transitions only
            episodes_df: Completed ON->OFF irrigation episodes
            summary: Aggregated counts, thresholds, durations, and optional water estimates
        """
        self.controller.reset()
        self.pump_simulator.reset()

        sorted_df = df.sort_values(self.ts_col, kind="mergesort").reset_index(drop=True)
        timeline_rows: List[Dict[str, Any]] = []

        valid_count = 0
        invalid_count = 0
        sensor_fault_forced_off = 0
        outage_gaps_capped = 0
        prev_ts: Optional[pd.Timestamp] = None

        self.logger.info(
            "Starting Mean-to-Max replay | N=%d | Mean Threshold=%.6f%% | Max Threshold=%.6f%% | Flow Rate=%s",
            len(sorted_df),
            self.controller.mean_threshold,
            self.controller.max_threshold,
            f"{self.pump_simulator.flow_rate_lph} LPH" if self.pump_simulator.flow_rate_lph is not None else "Not configured",
        )

        for idx, row in sorted_df.iterrows():
            raw_ts = row.get(self.ts_col)
            sm_raw = row.get(self.soil_col)
            sensor_raw = row.get(self.raw_col) if self.raw_col in sorted_df.columns else None
            hum_raw = row.get("Ambient_Humidity") if "Ambient_Humidity" in sorted_df.columns else None

            val_res = self.validator.validate(
                soil_moisture=sm_raw,
                raw_sensor=sensor_raw,
                timestamp=raw_ts,
                ambient_humidity=hum_raw,
            )

            ts = val_res.timestamp if val_res.timestamp is not None else pd.NaT

            # Compute elapsed duration since previous valid timestamp without using future rows
            step_minutes = 0.0
            if prev_ts is not None and pd.notna(ts):
                dt_min = max(0.0, (ts - prev_ts).total_seconds() / 60.0)
                if dt_min > self.max_continuous_gap_minutes:
                    if self.pump_simulator.pump_state == PumpState.ON:
                        outage_gaps_capped += 1
                    step_minutes = self.default_step_minutes
                else:
                    step_minutes = dt_min

            if val_res.is_valid:
                valid_count += 1
            else:
                invalid_count += 1

            decision = self.controller.step(val_res)
            if not decision.is_valid and decision.transitioned:
                sensor_fault_forced_off += 1

            event = self.pump_simulator.apply_command(
                target_pump_state=decision.pump_state,
                timestamp=ts if pd.notna(ts) else prev_ts,
                soil_moisture=decision.soil_moisture,
                reason=decision.reason,
                step_minutes=step_minutes,
            )

            if event is not None:
                self.logger.info(
                    "[%s] %s | Valve=%s | Soil_Moisture=%s | Reason=%s",
                    event.timestamp,
                    event.event_type,
                    event.valve_state,
                    f"{event.soil_moisture:.2f}%" if event.soil_moisture is not None else "N/A",
                    event.reason,
                )

            timeline_rows.append(
                {
                    "record_index": int(idx),
                    "timestamp": ts,
                    "soil_moisture": decision.soil_moisture,
                    "raw_sensor": val_res.raw_sensor,
                    "is_valid": decision.is_valid,
                    "validation_status": val_res.status_code,
                    "soil_condition": decision.soil_condition,
                    "control_status": decision.status.value,
                    "pump_state": self.pump_simulator.pump_state.value,
                    "valve_state": self.pump_simulator.valve_state,
                    "transitioned": decision.transitioned,
                    "step_minutes_active": round(step_minutes, 2) if self.pump_simulator.pump_state == PumpState.ON else 0.0,
                    "cumulative_observed_active_minutes": round(self.pump_simulator.total_observed_active_minutes, 2),
                    "reason": decision.reason,
                }
            )

            if pd.notna(ts):
                prev_ts = ts

        # Close any open episode cleanly at end of dataset without modifying data
        if prev_ts is not None:
            close_ev = self.pump_simulator.close_open_episode(
                timestamp=prev_ts,
                soil_moisture=timeline_rows[-1]["soil_moisture"] if timeline_rows else None,
                reason="End of historical dataset replay window",
            )
            if close_ev is not None:
                self.logger.info("[%s] %s | End of replay", close_ev.timestamp, close_ev.event_type)

        timeline_df = pd.DataFrame(timeline_rows)
        events_df = pd.DataFrame([asdict(e) for e in self.pump_simulator.events])
        episodes_df = pd.DataFrame([asdict(ep) for ep in self.pump_simulator.episodes])

        sim_status = self.pump_simulator.get_status()
        summary: Dict[str, Any] = {
            "mean_threshold": round(self.controller.mean_threshold, 6),
            "max_threshold": round(self.controller.max_threshold, 6),
            "threshold_source": self.config["irrigation"].get("threshold_source", "Configured YAML"),
            "total_records": int(len(sorted_df)),
            "valid_records": int(valid_count),
            "invalid_records": int(invalid_count),
            "pump_on_events": int(sim_status["pump_on_events"]),
            "pump_off_events": int(sim_status["pump_off_events"]),
            "completed_episodes": int(len(episodes_df)),
            "sensor_fault_forced_off_transitions": int(sensor_fault_forced_off),
            "outage_gaps_capped_count": int(outage_gaps_capped),
            "total_observed_irrigation_minutes": sim_status["total_observed_active_minutes"],
            "total_observed_irrigation_hours": sim_status["total_observed_active_hours"],
            "total_wall_clock_irrigation_minutes": sim_status["total_wall_clock_active_minutes"],
            "total_wall_clock_irrigation_hours": round(sim_status["total_wall_clock_active_minutes"] / 60.0, 2),
            "flow_rate_lph": sim_status["flow_rate_lph"],
            "estimated_water_liters_simulated": sim_status["estimated_water_liters"],
            "simulated_hardware": True,
        }

        if save_outputs and project_root is not None:
            root = Path(project_root)
            paths = self.config["paths"]
            res_dir = root / paths["results_dir"]
            met_dir = root / paths["metrics_dir"]
            log_dir = root / paths["logs_dir"]
            for d in (res_dir, met_dir, log_dir):
                d.mkdir(parents=True, exist_ok=True)

            timeline_df.to_csv(met_dir / "simulation_timeline.csv", index=False)
            events_df.to_csv(log_dir / "irrigation_events.csv", index=False)
            episodes_df.to_csv(met_dir / "irrigation_episodes.csv", index=False)
            with open(met_dir / "simulation_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, default=str)

            stats = self.compute_dataset_statistics(sorted_df)
            with open(met_dir / "soil_moisture_stats.json", "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2, default=str)

        return timeline_df, events_df, episodes_df, summary

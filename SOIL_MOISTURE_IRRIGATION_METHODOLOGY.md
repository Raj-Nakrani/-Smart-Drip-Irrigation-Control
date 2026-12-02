# Mean-to-Maximum Soil Moisture Irrigation Methodology

**Crop:** Jamun (*Syzygium cumini*)  
**Primary Control Variable:** `Soil_Moisture` (Volumetric Water Content, %)  
**Mode:** Historical Sensor Replay & Software Pump Simulation (`PumpSimulator`), Hardware-Ready for ESP32  
**Independence Guarantee:** Completely decoupled from MobileNetV2 foliar disease predictions (`Anthracnose`, `Leaf Spot`, `Healthy`).

---

## 1. Control Problem & Mathematical Formulation

The irrigation controller acts as a stateful two-threshold hysteresis automaton governed exclusively by validated volumetric soil moisture $S(t)$ at chronological timestamp $t$.

Let:
- $M = 17.781529\%$ (`17.78%`) = **Mean Threshold** (arithmetic mean of valid `Soil_Moisture` observations in `hybrid_17_vwc_inf_zero.csv`, $N = 4,465$).
- $X = 40.236697\%$ (`40.24%`) = **Maximum Threshold** (maximum valid `Soil_Moisture` observation in `hybrid_17_vwc_inf_zero.csv`, $N = 4,465$).
- $P(t) \in \{\text{ON}, \text{OFF}\}$ = Simulated pump state at timestamp $t$.

Subject to $M < X$, the state transition law is:

$$P(t) = \begin{cases}
\text{OFF (SENSOR\_FAULT)}, & \text{if } S(t) \text{ or raw probe signal is invalid} \\
\text{ON}, & \text{if } S(t) \le M \\
\text{OFF}, & \text{if } S(t) \ge X \\
P(t-1), & \text{if } M < S(t) < X
\end{cases}$$

Where initial pump state $P(0) = \text{OFF}$, and valve state tracks the pump cleanly (`OPEN` when `ON`, `CLOSED` when `OFF`).

---

## 2. Sensor Validation & Fail-Safe Architecture

Before any reading reaches `MeanMaxIrrigationController`, `SensorValidator` inspects:
1. **Timestamp integrity:** `DateTime` must parse validly and cannot be `NaT`.
2. **Numerical integrity:** Rejects `None`, `NaN`, and `±Inf`.
3. **Probe disconnection / `INF -> 0` fault:** Rejects `Soil_Moisture_Sensor <= 0.0` (1,751 rows in the dataset) and the associated piecewise conversion artifact `Soil_Moisture ≈ 91.109284%`.
4. **Physical plausibility bounds:** Rejects `Soil_Moisture < 0%` or `Soil_Moisture > 60%`.

On any fault:
- The controller **never** interprets a disconnected sensor as dry soil.
- `P(t)` is immediately forced to `OFF`, valve is `CLOSED`, `SENSOR_FAULT` is logged, and an explicit warning is attached.

---

## 3. Software Simulation & Chronological Replay Rules

1. Historical CSV rows are sorted strictly by `DateTime` (`mergesort`) and streamed row-by-row with **zero look-ahead bias**.
2. `PumpSimulator` records transition logs (`PUMP_ON` / `PUMP_OFF`) **only when the state actually changes** (`OFF -> ON` or `ON -> OFF`).
3. Both **wall-clock duration** (`stop_time - start_time`) and **observed telemetry active duration** (capping multi-day missing-data outages at `max_continuous_gap_minutes = 120` min) are tracked transparently.
4. Water volume is computed **only when `flow_rate_lph` is explicitly provided**:
   $$\text{Water Consumed (L)} = \text{Flow Rate (L/h)} \times \frac{\text{Duration (min)}}{60}$$
   When `flow_rate_lph` is `null`, duration and transition counts are reported without inventing consumption numbers.

---

## 4. Hardware Transition Path (Future ESP32 Integration)

`PumpSimulator` implements `AbstractActuatorController`. Replacing it with `ESP32HardwareController` requires zero changes to `SensorValidator`, `MeanMaxIrrigationController`, or `HistoricalIrrigationSimulator`. Recommended hardware safety includes opto-isolated relays / MOSFETs with flyback diodes, a Normally-Closed (NC) solenoid valve (defaults closed on power loss), capacitive moisture probes, ESP32 watchdog timer, and a physical inline kill switch.

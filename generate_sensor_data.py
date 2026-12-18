import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import PROCESSED, FIGURES, EQUIPMENT

# -----------------------------
# 1. Settings
# -----------------------------
rng = np.random.default_rng(42)
cal = json.loads((PROCESSED / "calibration.json").read_text())

BASELINE = {
    "pump":       {"vibration": 2.2, "temperature": 55.0, "pressure": 12.0, "current": 45.0},
    "compressor": {"vibration": 3.0, "temperature": 75.0, "pressure": 8.0,  "current": 90.0},
}
FAULT_TYPES = {
    "pump":       ["bearing_wear", "cavitation", "seal_leak", "overheating"],
    "compressor": ["bearing_wear", "air_leak", "valve_failure", "overheating"],
}
SENSORS = ["vibration", "temperature", "pressure", "current"]

times = pd.date_range("2026-01-01", periods=30 * 144, freq="10min")
n = len(times)
hour = times.hour + times.minute / 60

all_machines, events = [], []
event_no = 1

for eq in EQUIPMENT:
    base = BASELINE[eq["equipment_type"]]

    # -----------------------------
    # 2. Ambient Temperature
    # -----------------------------
    ambient = cal["ambient"][eq["site"]] + 3 * np.sin((hour - 8) / 24 * 2 * np.pi) + rng.normal(0, 0.4, n)

    # -----------------------------
    # 3. Operating State
    # -----------------------------
    state = np.array(["RUNNING"] * n, dtype=object)
    i = 72
    while i < n:
        i += rng.integers(30 * 6, 80 * 6)
        idle = rng.integers(2 * 6, 8 * 6)
        state[i:i + idle] = "IDLE"
        i += idle
    running = state == "RUNNING"

    # -----------------------------
    # 4. Normal Sensor Readings
    # -----------------------------
    data = {}
    for s in SENSORS:
        value = base[s] * (1 + rng.normal(0, cal["noise"][s], n))
        if s == "temperature":
            value += 0.4 * (ambient - 27)
            idle_value = ambient + 5
        elif s == "pressure":
            idle_value = np.full(n, 1.0)
        else:
            idle_value = np.full(n, base[s] * 0.05)
        data[s] = np.where(running, value, idle_value)

    df = pd.DataFrame({"timestamp": times, "equipment_id": eq["equipment_id"],
                       "equipment_type": eq["equipment_type"], "site": eq["site"],
                       "operating_state": state, "ambient_temp_c": ambient.round(2), **data})
    df["fault_type"] = "normal"
    df["is_anomaly"] = 0

    # -----------------------------
    # 5. Fault Injection
    # -----------------------------
    starts = np.linspace(8 * 144, n - 2 * 144, 4).astype(int) + rng.integers(0, 144, 4)
    for fault, start in zip(rng.permutation(FAULT_TYPES[eq["equipment_type"]]), starts):
        length = rng.integers(6 * 6, 30 * 6)
        rows = df.index[start:start + length]

        df.loc[rows, "operating_state"] = "RUNNING"
        for s in SENSORS:
            df.loc[rows, s] = base[s] * (1 + rng.normal(0, cal["noise"][s], len(rows)))
        df.loc[rows, "temperature"] += 0.4 * (ambient[start:start + length] - 27)

        severity = np.clip(np.linspace(0, 1.7, len(rows)), 0, 1)
        effect = cal["faults"][fault]
        df.loc[rows, "vibration"] *= 1 + effect.get("vibration", 0) * severity
        df.loc[rows, "pressure"] *= 1 + effect.get("pressure", 0) * severity
        df.loc[rows, "current"] *= 1 + effect.get("current", 0) * severity
        df.loc[rows, "temperature"] += effect.get("temp_add", 0) * severity

        df.loc[rows, "fault_type"] = fault
        df.loc[rows, "is_anomaly"] = 1
        events.append({"event_id": f"EV-{event_no:03d}", "equipment_id": eq["equipment_id"],
                       "fault_type": fault, "start": times[start],
                       "end": times[min(start + length, n - 1)], "hours": round(length / 6, 1)})
        event_no += 1

    all_machines.append(df)

# -----------------------------
# 6. Save Dataset
# -----------------------------
sensors = pd.concat(all_machines, ignore_index=True)
sensors[SENSORS] = sensors[SENSORS].round(3)
sensors.to_csv(PROCESSED / "sensor_readings.csv", index=False)
pd.DataFrame(events).to_csv(PROCESSED / "fault_events.csv", index=False)
print(f"Saved {len(sensors):,} readings and {len(events)} fault events")
print(sensors.groupby("equipment_id")["is_anomaly"].mean().round(3).rename("share of fault readings"))

# -----------------------------
# 7. Plot One Machine
# -----------------------------
eq_id = "PMP-KRT-101"
part = sensors[sensors.equipment_id == eq_id]
fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
for ax, s in zip(axes, SENSORS):
    ax.plot(part.timestamp, part[s], linewidth=0.5)
    ax.fill_between(part.timestamp, part[s].min(), part[s].max(),
                    where=part.is_anomaly == 1, color="orange", alpha=0.3)
    ax.set_ylabel(s)
axes[0].set_title(f"{eq_id}: synthetic readings (orange = injected fault)")
fig.tight_layout()
fig.savefig(FIGURES / f"synthetic_{eq_id}.png", dpi=120)
print(f"Chart saved to {FIGURES}")

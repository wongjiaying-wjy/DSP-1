import json
import numpy as np
import pandas as pd
from config import DATASETS, PROCESSED, REPORTS

table = []

# -----------------------------
# 1. Helper Functions
# -----------------------------
def remember(name, value, source):
    table.append({"parameter": name, "value": round(value, 4), "source": source})
    print(f"{name:28s} = {value:8.3f}   ({source})")


def percent_change(during, before):
    return (during.mean() - before.mean()) / abs(before.mean())


def read_skab(folder, numbers):
    return [pd.read_csv(DATASETS / folder / f"{n}.csv", sep=";") for n in numbers
            if (DATASETS / folder / f"{n}.csv").exists()]


def fault_effect(files):
    results = []
    for df in files:
        fault, normal = df[df.anomaly == 1], df[df.anomaly == 0]
        results.append({
            "vibration": percent_change(fault.Accelerometer1RMS, normal.Accelerometer1RMS),
            "pressure": percent_change(fault.Pressure, normal.Pressure),
            "current": percent_change(fault.Current, normal.Current),
            "temp_add": fault.Temperature.mean() - normal.Temperature.mean(),
        })
    return pd.DataFrame(results, columns=["vibration", "pressure", "current", "temp_add"]).median()

# -----------------------------
# 2. Sensor Noise (SKAB)
# -----------------------------
print("\n--- Noise ---")
normal = pd.read_csv(DATASETS / "anomaly-free" / "anomaly-free.csv", sep=";")
default_noise = {"vibration": 0.04, "temperature": 0.015, "pressure": 0.04, "current": 0.03}
noise = {}
for ours, theirs in [("vibration", "Accelerometer1RMS"), ("temperature", "Temperature"),
                     ("pressure", "Pressure"), ("current", "Current")]:
    x = normal[theirs]
    if x.min() <= 0:
        noise[ours] = default_noise[ours]
        remember(f"noise.{ours}", noise[ours], "default (SKAB values cross zero)")
        continue
    jitter = x.diff().std() / np.sqrt(2) / x.mean()
    if jitter >= 0.08:
        noise[ours] = default_noise[ours]
        remember(f"noise.{ours}", noise[ours], "default (SKAB 1-second noise too high)")
        continue
    noise[ours] = float(max(jitter, 0.01))
    remember(f"noise.{ours}", noise[ours], "SKAB anomaly-free (short-term jitter)")

# -----------------------------
# 3. Default Fault Patterns
# -----------------------------
faults = {
    "bearing_wear":  {"vibration": 1.6,   "temp_add": 12, "current": 0.05},
    "cavitation":    {"pressure": -0.25,  "vibration": 0.5},
    "seal_leak":     {"pressure": -0.20,  "current": -0.08, "temp_add": 4},
    "overheating":   {"temp_add": 20,     "current": 0.08},
    "air_leak":      {"pressure": -0.18,  "current": 0.10, "temp_add": 6},
    "valve_failure": {"vibration": 0.8,   "temp_add": 8},
}

# -----------------------------
# 4. Fault Patterns from SKAB
# -----------------------------
print("\n--- SKAB fault patterns ---")
cav, cav_source = fault_effect(read_skab("other", [12, 13])), "SKAB other/12-13"
if not cav.pressure < 0:
    cav, cav_source = fault_effect(read_skab("valve1", range(0, 17))), "SKAB valve1"
if cav.pressure < 0:
    faults["cavitation"] = {"pressure": cav.pressure, "vibration": max(cav.vibration, 0)}
    remember("cavitation.pressure", cav.pressure, cav_source)
    remember("cavitation.vibration", max(cav.vibration, 0), cav_source)

leak = fault_effect(read_skab("other", [1, 2, 3, 4]))
if leak.pressure < 0:
    faults["seal_leak"]["pressure"] = leak.pressure
    remember("seal_leak.pressure", leak.pressure, "SKAB other/1-4")

imb = fault_effect(read_skab("other", [5, 6, 7, 8, 9]))
if imb.vibration > 0:
    faults["bearing_wear"]["vibration"] = imb.vibration
    remember("bearing_wear.vibration", imb.vibration, "SKAB other/5-9")

hot = fault_effect(read_skab("other", [14]))
if hot.temp_add >= 2:
    faults["overheating"]["temp_add"] = hot.temp_add
    remember("overheating.temp_add", hot.temp_add, "SKAB other/14")

# -----------------------------
# 5. Air Leak Pattern (MetroPT-3)
# -----------------------------
print("\n--- MetroPT-3 air leak ---")
metro = pd.read_csv(DATASETS / "MetroPT3(AirCompressor).csv",
                    usecols=["timestamp", "Reservoirs", "Oil_temperature", "Motor_current"],
                    parse_dates=["timestamp"])
leaks = [("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"),
         ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00")]

effects = []
for start, end in leaks:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    during = metro[(metro.timestamp >= start) & (metro.timestamp <= end)]
    before = metro[(metro.timestamp >= start - pd.Timedelta(days=7)) &
                   (metro.timestamp < start - pd.Timedelta(hours=12))]
    run_d, run_b = during[during.Motor_current > 1], before[before.Motor_current > 1]
    effects.append({"pressure": percent_change(during.Reservoirs, before.Reservoirs),
                    "current": percent_change(run_d.Motor_current, run_b.Motor_current),
                    "temp_add": during.Oil_temperature.mean() - before.Oil_temperature.mean()})

air = pd.DataFrame(effects).median()
faults["air_leak"] = {"pressure": air.pressure, "current": air.current, "temp_add": air.temp_add}
remember("air_leak.pressure", air.pressure, "MetroPT-3, 4 leaks")
remember("air_leak.current", air.current, "MetroPT-3, 4 leaks")
remember("air_leak.temp_add", air.temp_add, "MetroPT-3, 4 leaks")

# -----------------------------
# 6. Site Temperatures (MET Malaysia)
# -----------------------------
print("\n--- MET Malaysia ---")
met = pd.read_csv(next(DATASETS.glob("met_station_temperature*.csv")))
met.columns = [c.strip() for c in met.columns]
met["station"] = met["Selected meteorological station"].str.strip()
met["mean_temp_c"] = (pd.to_numeric(met["Minimum Mean temperature in Celcius"], errors="coerce") +
                      pd.to_numeric(met["Maximum Mean temperature in Celcius"], errors="coerce")) / 2
recent = met[met["Year"] >= 2015]

site_station = {"Kerteh": "Kerteh", "Pengerang": "Senai", "Bintulu": "Bintulu",
                "Labuan": "Labuan", "Miri": "Miri"}
ambient = {}
for site, station in site_station.items():
    ambient[site] = float(recent.loc[recent.station == station, "mean_temp_c"].mean())
    remember(f"ambient.{site}", ambient[site], f"MET Malaysia {station} 2015-2021")

# -----------------------------
# 7. Save Calibration
# -----------------------------
calibration = {"noise": noise,
               "faults": {f: {k: float(v) for k, v in d.items()} for f, d in faults.items()},
               "ambient": ambient}
(PROCESSED / "calibration.json").write_text(json.dumps(calibration, indent=2))
pd.DataFrame(table).to_csv(REPORTS / "calibration_table.csv", index=False)
print(f"\nSaved {PROCESSED / 'calibration.json'}")

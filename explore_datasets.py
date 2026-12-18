import pandas as pd
import matplotlib.pyplot as plt
from pypdf import PdfReader
from config import DATASETS, REPORTS, FIGURES

summary = []

# -----------------------------
# 1. SKAB Pump Dataset
# -----------------------------
normal = pd.read_csv(DATASETS / "anomaly-free" / "anomaly-free.csv", sep=";")
print("\n=== SKAB ===")
print("Columns:", list(normal.columns))
print(normal[["Accelerometer1RMS", "Pressure", "Temperature", "Current"]].describe().round(3))

skab_files, skab_rows, skab_anomalies = 0, 0, 0
for folder in ["valve1", "valve2", "other"]:
    for csv_file in sorted((DATASETS / folder).glob("*.csv")):
        df = pd.read_csv(csv_file, sep=";")
        skab_files += 1
        skab_rows += len(df)
        skab_anomalies += int(df["anomaly"].sum())

print(f"Experiment files: {skab_files}, rows: {skab_rows:,}, anomaly rows: {skab_anomalies:,}")
summary.append({"dataset": "SKAB", "type": "Sensor time series (pump)",
                "size": f"{skab_files + 1} files, {skab_rows + len(normal):,} rows",
                "use": "Noise levels and fault patterns"})

fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
for ax, col in zip(axes, ["Accelerometer1RMS", "Pressure", "Temperature", "Current"]):
    ax.plot(normal[col].values, linewidth=0.6)
    ax.set_ylabel(col, fontsize=8)
axes[0].set_title("SKAB anomaly-free run: normal pump behaviour")
fig.tight_layout()
fig.savefig(FIGURES / "skab_normal.png", dpi=120)
plt.close(fig)

# -----------------------------
# 2. MetroPT-3 Compressor Dataset
# -----------------------------
metro = pd.read_csv(DATASETS / "MetroPT3(AirCompressor).csv",
                    usecols=["timestamp", "Reservoirs", "Oil_temperature", "Motor_current"],
                    parse_dates=["timestamp"])
print("\n=== MetroPT-3 ===")
print("Rows:", f"{len(metro):,}", "| from", metro.timestamp.min(), "to", metro.timestamp.max())
print(metro.describe().round(2))
summary.append({"dataset": "MetroPT-3", "type": "Sensor time series (compressor)",
                "size": f"{len(metro):,} rows", "use": "Air-leak fault pattern"})

window = metro[(metro.timestamp >= "2020-04-16") & (metro.timestamp < "2020-04-19")]
fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
for ax, col in zip(axes, ["Reservoirs", "Motor_current", "Oil_temperature"]):
    ax.plot(window.timestamp, window[col], linewidth=0.4)
    ax.axvspan(pd.Timestamp("2020-04-18"), pd.Timestamp("2020-04-18 23:59"), color="red", alpha=0.15)
    ax.set_ylabel(col, fontsize=8)
axes[0].set_title("MetroPT-3: before and during the 18 Apr 2020 air leak (red)")
fig.tight_layout()
fig.savefig(FIGURES / "metropt_air_leak.png", dpi=120)
plt.close(fig)

# -----------------------------
# 3. MET Malaysia Temperature
# -----------------------------
met = pd.read_csv(next(DATASETS.glob("met_station_temperature*.csv")))
met.columns = [c.strip() for c in met.columns]
met["station"] = met["Selected meteorological station"].str.strip()
tmin = pd.to_numeric(met["Minimum Mean temperature in Celcius"], errors="coerce")
tmax = pd.to_numeric(met["Maximum Mean temperature in Celcius"], errors="coerce")
met["mean_temp_c"] = (tmin + tmax) / 2

our_stations = ["Kerteh", "Senai", "Bintulu", "Labuan", "Miri"]
recent = met[(met["Year"] >= 2015) & (met["station"].isin(our_stations))]
station_temp = recent.groupby("station")["mean_temp_c"].mean().round(2)
print("\n=== MET Malaysia ===")
print(station_temp)
summary.append({"dataset": "MET Malaysia (data.gov.my)", "type": "Annual weather by station",
                "size": f"{len(met)} rows, {met['station'].nunique()} stations",
                "use": "Ambient temperature per site"})

station_temp.plot.bar(title="Mean temperature 2015-2021 at our sites' stations", ylabel="°C", ylim=(26, 29))
plt.tight_layout()
plt.savefig(FIGURES / "met_temperature.png", dpi=120)
plt.close()

# -----------------------------
# 4. Inspection Images
# -----------------------------
defect = sum(len(list(DATASETS.rglob(f"def_front/*.{ext}"))) for ext in ("jpeg", "jpg", "png"))
ok = sum(len(list(DATASETS.rglob(f"ok_front/*.{ext}"))) for ext in ("jpeg", "jpg", "png"))
corrosion = sum(len(list((DATASETS / "train" / "images").glob(f"*.{ext}"))) for ext in ("jpeg", "jpg", "png"))
print("\n=== Images ===")
print(f"Casting: {defect:,} defect, {ok:,} ok | Roboflow corrosion photos: {corrosion:,}")
summary.append({"dataset": "Kaggle casting (pump impellers)", "type": "Labelled images",
                "size": f"{defect:,} defect + {ok:,} ok", "use": "Inspection evidence"})
summary.append({"dataset": "Roboflow corrosion", "type": "Images with rust boxes",
                "size": f"{corrosion:,} photos", "use": "Corrosion evidence"})

# -----------------------------
# 5. PDF Manuals
# -----------------------------
print("\n=== PDFs ===")
for pdf in sorted(DATASETS.glob("*.pdf")):
    pages = len(PdfReader(pdf).pages)
    print(f"{pdf.name}: {pages} pages")
    summary.append({"dataset": pdf.stem[:45], "type": "PDF manual",
                    "size": f"{pages} pages", "use": "Maintenance knowledge"})

# -----------------------------
# 6. Save Summary Table
# -----------------------------
table = pd.DataFrame(summary)
table.to_csv(REPORTS / "dataset_summary.csv", index=False)
print("\n", table.to_string(index=False))
print(f"\nCharts saved to {FIGURES}")

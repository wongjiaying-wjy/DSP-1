import pandas as pd
import matplotlib.pyplot as plt
from config import PROCESSED, REPORTS, FIGURES

SENSORS = ["vibration", "temperature", "pressure", "current"]
TEXT_COLS = ["equipment_id", "equipment_type", "site", "operating_state", "fault_type"]
KEY = ["equipment_id", "timestamp"]          # the two columns that identify one reading
WINDOW = 6                                   # 6 readings x 10 min = 1 hour
TRAIN_DAYS = 7

# =====================================================================
# DATA PREPARATION
# =====================================================================

# ---------------------------------------------------------------------
# Load dataset
# ---------------------------------------------------------------------
df = pd.read_csv(PROCESSED / "sensor_readings.csv", na_values=["", "?", "NA"])
print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]} | Cells: {df.size:,}")

# ---------------------------------------------------------------------
# Structure of dataset
# ---------------------------------------------------------------------
print("\n--- Column types ---")
print(df.dtypes)

# ---------------------------------------------------------------------
# Data quality check
# ---------------------------------------------------------------------
print("\n--- Duplicated rows ---")
print(df.duplicated().sum())

print("\n--- Missing values per column ---")
print(df.isna().sum())

# ---------------------------------------------------------------------
# Basic summary
# ---------------------------------------------------------------------
print("\n--- Basic summary ---")
print("Machines:", df["equipment_id"].nunique())
print("Sites:", df["site"].nunique())
print(df["equipment_type"].value_counts())
print(df["operating_state"].value_counts())

# ---------------------------------------------------------------------
# Distribution of fault labels
# ---------------------------------------------------------------------
fault_counts = df["fault_type"].value_counts()
print("\n--- Fault labels ---")
print(pd.DataFrame({"count": fault_counts,
                    "percent": (100 * fault_counts / len(df)).round(1)}))

fig, ax = plt.subplots(figsize=(8, 4))
colors = ["grey" if f == "normal" else "tab:red" for f in fault_counts.index]
bars = ax.bar(fault_counts.index, fault_counts.values, color=colors)
ax.bar_label(bars, labels=[f"{v:,} ({100 * v / len(df):.1f}%)" for v in fault_counts.values], fontsize=8)
ax.set_title("Readings by fault label")
ax.set_ylabel("Number of readings")
plt.xticks(rotation=20)
fig.tight_layout()
fig.savefig(FIGURES / "fault_label_distribution.png", dpi=120)
plt.close(fig)

# =====================================================================
# DATA PREPROCESSING
# =====================================================================
quality = []


def record(step, data):
    quality.append({"step": step, "rows": len(data),
                    "missing_sensor_values": int(data[SENSORS].isna().sum().sum())})


record("Loaded", df)

# ---------------------------------------------------------------------
# Step 1: Duplicate check
# Purpose: To make sure no reading is counted twice.
# ---------------------------------------------------------------------
print("\n--- Step 1: Duplicates ---")
print("Fully repeated rows:", df.duplicated().sum())
print("Same machine at the same time:", df.duplicated(KEY).sum())
df = df.drop_duplicates(KEY)
record("Step 1: duplicates removed", df)

# ---------------------------------------------------------------------
# Step 2: Variable types and category labels
# Purpose: To store dates as dates and numbers as numbers, and make category labels consistent.
# ---------------------------------------------------------------------
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
for col in SENSORS + ["ambient_temp_c", "is_anomaly"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")      # text that is not a number -> NaN

for col in TEXT_COLS:
    df[col] = df[col].astype(str).str.strip()
df["operating_state"] = df["operating_state"].str.upper()
df["equipment_type"] = df["equipment_type"].str.lower()

print("\n--- Step 2: Category labels ---")
for col in TEXT_COLS:
    print(f"{col}: {sorted(df[col].unique())}")
print("Unreadable timestamps:", df["timestamp"].isna().sum())
df = df.dropna(subset=["timestamp"])
record("Step 2: types converted", df)

# ---------------------------------------------------------------------
# Step 3: Physical range check
# Purpose: To remove readings that are physically impossible (sensor errors).
# ---------------------------------------------------------------------
LIMITS = {"vibration": (0, 50), "temperature": (0, 150), "pressure": (0, 50),
          "current": (0, 500), "ambient_temp_c": (15, 45)}
print("\n--- Step 3: Out-of-range readings ---")
for col, (low, high) in LIMITS.items():
    bad = (df[col] < low) | (df[col] > high)
    print(f"{col}: {bad.sum()} outside {low}-{high}")
    df[col] = df[col].mask(bad)                              # impossible value -> NaN
record("Step 3: impossible values masked", df)

# ---------------------------------------------------------------------
# Step 4: Regular time interval
# Purpose: To give every machine exactly one reading every 10 minutes.
# ---------------------------------------------------------------------
df = df.sort_values(KEY)
gaps = (df.groupby("equipment_id")["timestamp"].diff().dropna() != pd.Timedelta(minutes=10)).sum()
print("\n--- Step 4: Irregular time steps ---")
print(gaps)

regular = []
for eq_id, part in df.groupby("equipment_id"):
    part = part.set_index("timestamp")
    part = part.reindex(pd.date_range(part.index.min(), part.index.max(), freq="10min"))
    regular.append(part.rename_axis("timestamp").reset_index())
df = pd.concat(regular, ignore_index=True)
record("Step 4: resampled to 10 min", df)

# ---------------------------------------------------------------------
# Step 5: Missing values
# Purpose: To find the remaining gaps and fill each one in a sensible way.
# ---------------------------------------------------------------------
missing = df.isna().sum()
print("\n--- Step 5: Missing values before filling ---")
print(missing[missing > 0] if missing.sum() else "None")

filled = []
for eq_id, part in df.groupby("equipment_id", dropna=False):
    part = part.copy()
    part[SENSORS + ["ambient_temp_c"]] = part[SENSORS + ["ambient_temp_c"]].interpolate(limit=3)  # gaps up to 30 min
    part[TEXT_COLS] = part[TEXT_COLS].ffill()                # labels do not change within 10 min
    part["is_anomaly"] = part["is_anomaly"].fillna(0).astype(int)
    filled.append(part)
df = pd.concat(filled, ignore_index=True)
df = df.dropna(subset=SENSORS)                               # gaps longer than 30 min are removed
record("Step 5: missing values handled", df)
print("Missing sensor values after filling:", df[SENSORS].isna().sum().sum())

# ---------------------------------------------------------------------
# Step 6: Outlier check, IQR rule
# Purpose: To look for extreme values and decide whether they are errors.
# ---------------------------------------------------------------------
running = df[df["operating_state"] == "RUNNING"]


def outlier_mask(x):
    q1, q3 = x.quantile([0.25, 0.75])                     # 1st and 3rd quartiles
    h = 1.5 * (q3 - q1)                                   # 1.5 x interquartile range
    return (x < q1 - h) | (x > q3 + h)                    # values beyond the limits


outlier_rows = []
for etype, part in running.groupby("equipment_type"):
    for s in SENSORS:
        out = outlier_mask(part[s])
        outlier_rows.append({"equipment_type": etype, "sensor": s,
                             "min": round(part[s].min(), 2), "median": round(part[s].median(), 2),
                             "max": round(part[s].max(), 2), "outliers": int(out.sum()),
                             "outliers_during_faults_%": round(100 * part.loc[out, "is_anomaly"].mean(), 1)
                             if out.any() else 0})
outlier_table = pd.DataFrame(outlier_rows)
print("\n--- Step 6: Outliers (running readings) ---")
print(outlier_table.to_string(index=False))

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, s in zip(axes, SENSORS):
    pumps = running[running.equipment_type == "pump"]
    ax.boxplot([pumps.loc[pumps.is_anomaly == 0, s], pumps.loc[pumps.is_anomaly == 1, s]],
               tick_labels=["Normal", "Fault"])
    ax.set_title(f"Pump {s}")
fig.suptitle("Running pump readings: normal vs fault")
fig.tight_layout()
fig.savefig(FIGURES / "boxplot_normal_vs_fault.png", dpi=120)
plt.close(fig)

# Decision: outliers are kept. Most of them occur during fault periods, so they are the
# abnormal behaviour the model must detect, not data errors.

# ---------------------------------------------------------------------
# Step 7: Time-series features
# Purpose: To describe each sensor's trend, instability and sudden change over the last hour.
# ---------------------------------------------------------------------
group = df.groupby("equipment_id")
for s in SENSORS:
    df[f"{s}_rmean"] = group[s].transform(lambda x: x.rolling(WINDOW, min_periods=1).mean())  # trend
    df[f"{s}_rstd"] = group[s].transform(lambda x: x.rolling(WINDOW, min_periods=2).std()).fillna(0)  # instability
    df[f"{s}_roc"] = group[s].diff().fillna(0)                                                 # sudden change
feature_cols = [c for c in df.columns if c.endswith(("_rmean", "_rstd", "_roc"))]
print(f"\n--- Step 7: {len(feature_cols)} features created ---")

# ---------------------------------------------------------------------
# Step 8: Operating state
# Purpose: To mark which readings should be checked: running, and more than 1 hour after a restart.
# ---------------------------------------------------------------------
df["is_running"] = (df["operating_state"] == "RUNNING").astype(int)
restart = (df["is_running"] != group["is_running"].shift()).astype(int)
block = restart.groupby(df["equipment_id"]).cumsum()
df["steps_since_start"] = df.groupby(["equipment_id", block])["is_running"].cumsum()
df["monitored"] = ((df["is_running"] == 1) & (df["steps_since_start"] > WINDOW)).astype(int)
print("\n--- Step 8: Monitored readings ---")
print(df["monitored"].value_counts())

# ---------------------------------------------------------------------
# Step 9: Train & test split (by time)
# Purpose: To train on the first 7 healthy days and test on the remaining 23 days.
# ---------------------------------------------------------------------
train_end = df["timestamp"].min() + pd.Timedelta(days=TRAIN_DAYS)
df["split"] = (df["timestamp"] < train_end).map({True: "train", False: "test"})
print("\n--- Step 9: Split ---")
print(pd.crosstab(df["split"], df["is_anomaly"], margins=True))

# ---------------------------------------------------------------------
# Final analysis dataset
# Purpose: To keep only the columns needed for modelling and save them.
# ---------------------------------------------------------------------
analysis = df[["timestamp", "equipment_id", "equipment_type", "site", "operating_state",
               "ambient_temp_c", *SENSORS, *feature_cols, "monitored", "split",
               "fault_type", "is_anomaly"]]
# fault_type and is_anomaly are kept for evaluation only, never as model inputs (data leakage)

print("\n--- Final dataset ---")
print(analysis.shape)
print("Missing values left:", analysis.isna().sum().sum())

analysis.to_csv(PROCESSED / "sensor_features.csv", index=False)
pd.DataFrame(quality).to_csv(REPORTS / "data_quality_report.csv", index=False)
outlier_table.to_csv(REPORTS / "outlier_table.csv", index=False)
print("Saved sensor_features.csv, data_quality_report.csv and outlier_table.csv")


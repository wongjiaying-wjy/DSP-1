from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SENSORS = ["vibration", "temperature", "pressure", "current"]
UNITS = {"vibration": "mm/s", "temperature": "°C", "pressure": "bar", "current": "A"}

# -----------------------------
# 0. Folder Paths
# -----------------------------
ROOT = Path(__file__).parent
DATASET = ROOT / "dataset"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# -----------------------------
# 1. Load Data from the dataset Folder
# -----------------------------
df = pd.read_csv(DATASET / "sensor_features.csv", parse_dates=["timestamp"])
events = pd.read_csv(DATASET / "fault_events.csv", parse_dates=["start", "end"])

print("\n=== 1. DATASET OVERVIEW ===")
print("Rows, columns:", df.shape)
print("Time range:", df["timestamp"].min(), "to", df["timestamp"].max())
print("Equipment:", df["equipment_id"].nunique())
print(df.groupby(["equipment_type", "equipment_id", "site"]).size().rename("rows"))

# -----------------------------
# 2. Data Quality Check
# -----------------------------
print("\n=== 2. DATA QUALITY ===")
print("Missing values per column:")
missing = df.isna().sum()
print(missing[missing > 0] if missing.sum() > 0 else "No missing values")
print("Duplicate rows:", df.duplicated(subset=["timestamp", "equipment_id"]).sum())
print("Split:\n", df["split"].value_counts())

# -----------------------------
# 3. Operating State
# -----------------------------
print("\n=== 3. OPERATING STATE (%) ===")
state = pd.crosstab(df["equipment_type"], df["operating_state"], normalize="index") * 100
print(state.round(1))

running = df[df["operating_state"] == "RUNNING"]
print("Running rows:", len(running))

# -----------------------------
# 4. Class Balance
# -----------------------------
print("\n=== 4. CLASS BALANCE (RUNNING) ===")
balance = running["is_anomaly"].value_counts().rename({0: "normal", 1: "abnormal"})
print(balance)
print("Abnormal share: {:.1f}%".format(running["is_anomaly"].mean() * 100))

fig, ax = plt.subplots(figsize=(5, 4))
balance.plot(kind="bar", ax=ax, color=["#4C72B0", "#DD8452"])
ax.set_ylabel("Number of readings")
ax.set_title("Normal vs abnormal readings")
ax.tick_params(axis="x", rotation=0)
fig.tight_layout()
fig.savefig(FIGURES / "eda_class_balance.png", dpi=120)
plt.close(fig)

# -----------------------------
# 5. Descriptive Statistics
# -----------------------------
print("\n=== 5. DESCRIPTIVE STATISTICS (RUNNING, NORMAL) ===")
normal_run = running[running["is_anomaly"] == 0]
desc = normal_run.groupby("equipment_type")[SENSORS].describe().T
desc = desc.loc[(slice(None), ["mean", "std", "min", "50%", "max"]), :]
print(desc.round(2))
desc.round(3).to_csv(REPORTS / "eda_descriptive_stats.csv")

skew = normal_run.groupby("equipment_type")[SENSORS].skew()
print("\nSkewness:\n", skew.round(2))

# -----------------------------
# 6. Sensor Distributions
# -----------------------------
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for row, etype in enumerate(["pump", "compressor"]):
    for col, s in enumerate(SENSORS):
        ax = axes[row, col]
        sub = running[running["equipment_type"] == etype]
        ax.hist(sub.loc[sub["is_anomaly"] == 0, s], bins=50, alpha=0.7, label="normal", density=True)
        ax.hist(sub.loc[sub["is_anomaly"] == 1, s], bins=50, alpha=0.7, label="fault", density=True)
        ax.set_title(f"{etype} – {s} ({UNITS[s]})")
        if row == 0 and col == 0:
            ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "eda_sensor_histograms.png", dpi=120)
plt.close(fig)

# -----------------------------
# 7. Fault Events
# -----------------------------
print("\n=== 7. FAULT EVENTS ===")
print("Total events:", len(events))
ev = events.groupby("fault_type")["hours"].agg(["count", "mean", "min", "max"]).round(1)
print(ev)

fig, ax = plt.subplots(figsize=(8, 4))
events["fault_type"].value_counts().plot(kind="bar", ax=ax, color="#4C72B0")
ax.set_ylabel("Number of events")
ax.set_title("Fault events by type")
ax.tick_params(axis="x", rotation=30)
fig.tight_layout()
fig.savefig(FIGURES / "eda_fault_events.png", dpi=120)
plt.close(fig)

# -----------------------------
# 8. Normal vs Fault Comparison
# -----------------------------
print("\n=== 8. MEAN CHANGE DURING FAULTS vs NORMAL (%) ===")
rows = []
for etype, sub in running.groupby("equipment_type"):
    base = sub[sub["is_anomaly"] == 0][SENSORS].mean()
    for ftype, fsub in sub[sub["is_anomaly"] == 1].groupby("fault_type"):
        change = (fsub[SENSORS].mean() - base) / base * 100
        rows.append({"equipment_type": etype, "fault_type": ftype, **change.round(1).to_dict()})
comparison = pd.DataFrame(rows)
print(comparison.to_string(index=False))
comparison.to_csv(REPORTS / "eda_fault_comparison.csv", index=False)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for row, etype in enumerate(["pump", "compressor"]):
    sub = running[running["equipment_type"] == etype]
    groups = ["normal"] + sorted(sub.loc[sub["is_anomaly"] == 1, "fault_type"].unique())
    for col, s in enumerate(SENSORS):
        ax = axes[row, col]
        data = [sub.loc[sub["fault_type"] == g, s] for g in groups]
        ax.boxplot(data, tick_labels=groups, showfliers=False)
        ax.set_title(f"{etype} – {s} ({UNITS[s]})")
        ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(FIGURES / "eda_boxplot_by_fault.png", dpi=120)
plt.close(fig)

# -----------------------------
# 9. Time-Series Trend
# -----------------------------
machine = "PMP-KRT-101"
one = df[df["equipment_id"] == machine]
fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
for ax, s in zip(axes, SENSORS):
    ax.plot(one["timestamp"], one[s], lw=0.6)
    ax.plot(one["timestamp"], one[f"{s}_rmean"], lw=1.2, color="black")
    for _, e in events[events["equipment_id"] == machine].iterrows():
        ax.axvspan(e["start"], e["end"], color="red", alpha=0.2)
    ax.set_ylabel(f"{s}\n({UNITS[s]})")
axes[0].set_title(f"{machine}: sensor readings with 1-hour rolling mean (red = fault period)")
fig.tight_layout()
fig.savefig(FIGURES / f"eda_timeseries_{machine}.png", dpi=120)
plt.close(fig)


# -----------------------------
# 10. Correlation Analysis
# -----------------------------
def draw_heatmap(ax, corr, title):
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            value = corr.iloc[i, j]
            colour = "white" if abs(value) > 0.6 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color=colour)
    ax.set_title(title)
    return im


print("\n=== 10a. SENSOR CORRELATION (RUNNING, NORMAL) ===")
cols = SENSORS + ["ambient_temp_c"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"wspace": 0.6})
for ax, etype in zip(axes, ["pump", "compressor"]):
    corr = normal_run[normal_run["equipment_type"] == etype][cols].corr()
    print(f"\n{etype}\n", corr.round(2))
    im = draw_heatmap(ax, corr, f"{etype} sensor correlation")
fig.colorbar(im, ax=axes, shrink=0.8)
fig.savefig(FIGURES / "eda_correlation.png", dpi=120, bbox_inches="tight")
plt.close(fig)

print("\n=== 10b. FEATURE CORRELATION WITH ANOMALY LABEL ===")
features = [f"{s}_{k}" for s in SENSORS for k in ["rmean", "rstd", "roc"]]
label_corr = pd.DataFrame({
    etype: running[running["equipment_type"] == etype][SENSORS + features]
    .corrwith(running.loc[running["equipment_type"] == etype, "is_anomaly"])
    for etype in ["pump", "compressor"]
}).round(3)
print(label_corr)
label_corr.to_csv(REPORTS / "eda_label_correlation.csv")

fig, ax = plt.subplots(figsize=(5, 8))
im = draw_heatmap(ax, label_corr, "Correlation with anomaly label")
fig.colorbar(im, ax=ax, shrink=0.6)
fig.savefig(FIGURES / "eda_label_correlation.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# -----------------------------
# 11. Ambient Temperature by Site
# -----------------------------
print("\n=== 11. AMBIENT TEMPERATURE BY SITE ===")
amb = df.groupby("site")["ambient_temp_c"].agg(["mean", "min", "max"]).round(2)
print(amb)

fig, ax = plt.subplots(figsize=(8, 4))
df.boxplot(column="ambient_temp_c", by="site", ax=ax, showfliers=False)
ax.set_title("Ambient temperature by site")
ax.set_ylabel("°C")
plt.suptitle("")
fig.tight_layout()
fig.savefig(FIGURES / "eda_ambient_by_site.png", dpi=120)
plt.close(fig)

print("\nFigures saved to", FIGURES)

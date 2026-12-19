import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from config import PROCESSED, REPORTS, FIGURES

SENSORS = ["vibration", "temperature", "pressure", "current"]
FEATURES = SENSORS + [f"{s}_{k}" for s in SENSORS for k in ("rmean", "rstd", "roc")]
EXPECTED_SENSOR = {
    "bearing_wear": "vibration", "valve_failure": "vibration", "cavitation": "pressure",
    "seal_leak": "pressure", "overheating": "temperature", "air_leak": "current",
}
THRESHOLD_PERCENTILE = 99
Z_LIMIT = 3

# -----------------------------
# 1. Load Prepared Data
# -----------------------------
df = pd.read_csv(PROCESSED / "sensor_features.csv", parse_dates=["timestamp"])
events = pd.read_csv(PROCESSED / "fault_events.csv", parse_dates=["start", "end"])
df = df[df["monitored"] == 1].copy()
print("Monitored rows:", len(df))

# -----------------------------
# 2. Train One Model per Equipment Type
# -----------------------------
results, scored = [], []
for etype, sub in df.groupby("equipment_type"):
    train = sub[sub["split"] == "train"]
    test = sub[sub["split"] == "test"].copy()

    model = IsolationForest(n_estimators=100, random_state=42)
    model.fit(train[FEATURES])

    train_score = -model.score_samples(train[FEATURES])
    threshold = np.percentile(train_score, THRESHOLD_PERCENTILE)
    test["anomaly_score"] = -model.score_samples(test[FEATURES])
    test["predicted"] = (test["anomaly_score"] > threshold).astype(int)

    # -----------------------------
    # 3. Evaluate Against Known Fault Labels
    # -----------------------------
    y, p = test["is_anomaly"], test["predicted"]
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    results.append({
        "equipment_type": etype, "train_rows": len(train), "test_rows": len(test),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": round(precision_score(y, p), 3),
        "recall": round(recall_score(y, p), 3),
        "f1": round(f1_score(y, p), 3),
        "pr_auc": round(average_precision_score(y, test["anomaly_score"]), 3),
    })

    # -----------------------------
    # 4. Feature-Deviation (Z-Score) Against Normal Baseline
    # -----------------------------
    mean, std = train[SENSORS].mean(), train[SENSORS].std()
    for s in SENSORS:
        test[f"z_{s}"] = (test[s] - mean[s]) / std[s]
    scored.append(test)

scored = pd.concat(scored)
metrics = pd.DataFrame(results)
print("\n=== ANOMALY DETECTION RESULTS ===")
print(metrics.to_string(index=False))
metrics.to_csv(REPORTS / "isolation_forest_results.csv", index=False)

# -----------------------------
# 5. Match Rate: Does the Top Deviating Sensor Match the Fault?
# -----------------------------
rows = []
for _, e in events.iterrows():
    window = scored[(scored["equipment_id"] == e["equipment_id"]) &
                    (scored["timestamp"] >= e["start"]) & (scored["timestamp"] <= e["end"]) &
                    (scored["predicted"] == 1)]
    if window.empty:
        rows.append({"equipment_id": e["equipment_id"], "fault_type": e["fault_type"],
                     "detected": False, "top_sensor": None, "match": False})
        continue
    mean_abs_z = window[[f"z_{s}" for s in SENSORS]].abs().mean()
    top = mean_abs_z.idxmax().replace("z_", "")
    rows.append({"equipment_id": e["equipment_id"], "fault_type": e["fault_type"],
                 "detected": True, "top_sensor": top,
                 "match": top == EXPECTED_SENSOR[e["fault_type"]]})
match = pd.DataFrame(rows)
detected = match[match["detected"]]
print("\n=== FAULT EVENTS ===")
print(match.to_string(index=False))
print(f"\nEvents detected: {len(detected)}/{len(match)}")
print(f"Match rate: {detected['match'].mean() * 100:.1f}%")
match.to_csv(REPORTS / "feature_deviation_match.csv", index=False)

# -----------------------------
# 6. Example Alert Explanation
# -----------------------------
example = scored[(scored["predicted"] == 1) & (scored["fault_type"] == "bearing_wear")]
example = example.sort_values("anomaly_score", ascending=False).iloc[0]
z = {s: round(example[f"z_{s}"], 1) for s in SENSORS}
print("\n=== EXAMPLE ALERT ===")
print(example["equipment_id"], example["timestamp"], "score", round(example["anomaly_score"], 3))
print("z-scores:", z)
json.dump({"equipment_id": example["equipment_id"], "timestamp": str(example["timestamp"]),
           "anomaly_score": round(float(example["anomaly_score"]), 3), "z_scores": z},
          open(REPORTS / "example_alert.json", "w"), indent=2)

# -----------------------------
# 7. Figures
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, r in zip(axes, results):
    cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["Predicted normal", "Predicted fault"])
    ax.set_yticks([0, 1], ["Actual normal", "Actual fault"])
    ax.set_title(f"{r['equipment_type'].title()}")
fig.tight_layout()
fig.savefig(FIGURES / "if_confusion_matrix.png", dpi=150)
plt.close(fig)

machine = "PMP-KRT-101"
one = scored[scored["equipment_id"] == machine]
fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
axes[0].plot(one["timestamp"], one["vibration"], lw=0.6)
axes[0].scatter(one.loc[one["predicted"] == 1, "timestamp"], one.loc[one["predicted"] == 1, "vibration"],
                color="red", s=6, label="flagged by Isolation Forest", zorder=3)
axes[0].set_ylabel("Vibration (mm/s)")
axes[0].legend(loc="upper left")
axes[1].plot(one["timestamp"], one["anomaly_score"], lw=0.6, color="purple")
axes[1].set_ylabel("Anomaly score")
for _, e in events[events["equipment_id"] == machine].iterrows():
    for ax in axes:
        ax.axvspan(e["start"], e["end"], color="orange", alpha=0.2)
axes[0].set_title(f"{machine}: Isolation Forest alerts (orange = actual fault period)")
fig.tight_layout()
fig.savefig(FIGURES / "if_alerts_PMP-KRT-101.png", dpi=150)
plt.close(fig)

scored.to_csv(PROCESSED / "anomaly_results.csv", index=False)
print("\nSaved results and figures.")

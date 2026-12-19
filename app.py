
import io
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from sklearn.ensemble import IsolationForest

DATASET = Path(__file__).parent / "dataset"

SENSORS = ["vibration", "temperature", "pressure", "current"]
UNITS = {"vibration": "mm/s", "temperature": "°C", "pressure": "bar", "current": "A"}
IMAGE_FOLDER = DATASET / "images"
ROOT = Path(__file__).parent
YOLO_MODEL = next((p for p in [ROOT / "models" / "best.pt", ROOT / "best.pt"] if p.exists()),
                  ROOT / "models" / "best.pt")
YOLO_METRICS = next((p for p in [ROOT / "results" / "yolo_metrics.json", ROOT / "yolo_metrics.json"]
                     if p.exists()), ROOT / "results" / "yolo_metrics.json")
Z_LIMIT = 3

# -----------------------------
# 1. Page Configuration
# -----------------------------
st.set_page_config(page_title="PetroSense-VRAG", layout="wide")
st.title("PetroSense-VRAG")
st.caption("Evidence-grounded maintenance assistant for pumps and compressors (prototype)")

# -----------------------------
# 2. Load Data
# -----------------------------
FEATURES = SENSORS + [f"{s}_{k}" for s in SENSORS for k in ("rmean", "rstd", "roc")]

missing = [f for f in ["sensor_features.csv", "fault_events.csv", "knowledge_chunks.csv"]
           if not (DATASET / f).exists()]
if missing:
    st.error("Missing files in the dataset folder: " + ", ".join(missing))
    st.stop()


def run_isolation_forest(df):
    df = df[df["monitored"] == 1]
    scored = []
    for etype, sub in df.groupby("equipment_type"):
        train = sub[sub["split"] == "train"]
        test = sub[sub["split"] == "test"].copy()
        model = IsolationForest(n_estimators=100, random_state=42).fit(train[FEATURES])
        threshold = np.percentile(-model.score_samples(train[FEATURES]), 99)
        test["anomaly_score"] = -model.score_samples(test[FEATURES])
        test["predicted"] = (test["anomaly_score"] > threshold).astype(int)
        mean, std = train[SENSORS].mean(), train[SENSORS].std()
        for s in SENSORS:
            test[f"z_{s}"] = (test[s] - mean[s]) / std[s]
        scored.append(test)
    return pd.concat(scored)


@st.cache_data
def load_data():
    saved = DATASET / "anomaly_results.csv"
    if saved.exists():
        results = pd.read_csv(saved, parse_dates=["timestamp"])
    else:
        features = pd.read_csv(DATASET / "sensor_features.csv", parse_dates=["timestamp"])
        results = run_isolation_forest(features)
    events = pd.read_csv(DATASET / "fault_events.csv", parse_dates=["start", "end"])
    chunks = pd.read_csv(DATASET / "knowledge_chunks.csv")
    return results, events, chunks


results, events, chunks = load_data()

# -----------------------------
# 3. BM25 Keyword Search
# -----------------------------
def tokenize(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


@st.cache_resource
def build_bm25(texts):
    docs = [tokenize(t) for t in texts]
    counts = [Counter(d) for d in docs]
    lengths = np.array([len(d) for d in docs])
    doc_freq = Counter()
    for d in docs:
        doc_freq.update(set(d))
    n = len(docs)
    idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in doc_freq.items()}
    return counts, lengths, idf


counts, lengths, idf = build_bm25(tuple(chunks["text"]))


def search(query, top_k=5, k1=1.5, b=0.75):
    scores = np.zeros(len(counts))
    for word in set(tokenize(query)):
        if word not in idf:
            continue
        for i, c in enumerate(counts):
            tf = c.get(word, 0)
            if tf:
                scores[i] += idf[word] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / lengths.mean()))
    top = np.argsort(-scores)[:top_k]
    return chunks.iloc[top].assign(score=scores[top])

# -----------------------------
# 4. Sidebar Navigation
# -----------------------------
page = st.sidebar.radio("Page", ["Overview", "Anomaly Monitoring", "Alert Explanation",
                                 "Image Evidence", "Document Search", "Maintenance Chatbot"])
equipment = st.sidebar.selectbox("Equipment", sorted(results["equipment_id"].unique()))
machine = results[results["equipment_id"] == equipment]
alerts = machine[machine["predicted"] == 1]

# -----------------------------
# 4b. Image Evidence: YOLO Corrosion Segmentation
# -----------------------------
@st.cache_resource
def load_yolo():
    path = YOLO_MODEL if YOLO_MODEL.exists() else next(ROOT.glob("**/*.pt"), None)
    if path is None:
        return None
    from ultralytics import YOLO
    return YOLO(str(path))


def run_yolo(model, image, conf):
    result = model.predict(image, conf=conf, verbose=False)[0]
    boxed = Image.fromarray(result.plot()[:, :, ::-1])
    found = pd.DataFrame([
        {"damage": result.names[int(c)], "confidence": round(float(p), 2)}
        for c, p in zip(result.boxes.cls, result.boxes.conf)
    ], columns=["damage", "confidence"])

    # Share of the image covered by corrosion (from masks, or boxes if no masks)
    if result.masks is not None and len(result.masks):
        covered = result.masks.data.cpu().numpy().max(axis=0).mean()
    else:
        h, w = result.orig_shape
        canvas = np.zeros((h, w), dtype=bool)
        for x1, y1, x2, y2 in result.boxes.xyxy.cpu().numpy().astype(int):
            canvas[y1:y2, x1:x2] = True
        covered = canvas.mean()
    return boxed, found, float(covered) * 100


def describe_finding(found, coverage):
    if found.empty:
        return "none", "No visible corrosion was detected above the confidence threshold."
    if coverage < 10:
        severity = "light"
    elif coverage < 30:
        severity = "moderate"
    else:
        severity = "severe"
    text = (f"{len(found)} corrosion region(s) detected, covering about {coverage:.0f}% of the "
            f"image (highest confidence {found['confidence'].max():.2f}). "
            f"The visible corrosion is classed as {severity}.")
    return severity, text


def summarise_passages(question, passages, extra_terms, max_sentences=4):
    terms = set(tokenize(question)) | set(extra_terms)
    picked = []
    for r in passages.itertuples():
        for sentence in re.split(r"(?<=[.!?])\s+", str(r.text)):
            words = set(tokenize(sentence))
            score = len(words & terms)
            if score >= 2 and 40 < len(sentence) < 400:
                picked.append((score, sentence.strip(), f"{r.title}, p.{r.page}"))
    picked.sort(key=lambda x: -x[0])
    seen, answer = set(), []
    for _, sentence, source in picked:
        if sentence not in seen:
            seen.add(sentence)
            answer.append(f"- {sentence} [{source}]")
        if len(answer) == max_sentences:
            break
    return answer


# -----------------------------
# 5. Overview Page
# -----------------------------
if page == "Overview":
    summary = (results.groupby(["equipment_id", "equipment_type", "site"])
               .agg(readings=("predicted", "size"), alerts=("predicted", "sum"))
               .reset_index())
    c1, c2, c3 = st.columns(3)
    c1.metric("Equipment monitored", summary["equipment_id"].nunique())
    c2.metric("Readings analysed", f"{len(results):,}")
    c3.metric("Readings flagged", f"{int(results['predicted'].sum()):,}")
    st.subheader("Alerts by equipment")
    st.dataframe(summary, use_container_width=True, hide_index=True)

# -----------------------------
# 6. Anomaly Monitoring Page
# -----------------------------
elif page == "Anomaly Monitoring":
    sensor = st.selectbox("Sensor", SENSORS)
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    axes[0].plot(machine["timestamp"], machine[sensor], lw=0.6)
    axes[0].scatter(alerts["timestamp"], alerts[sensor], color="red", s=6, label="alert")
    axes[0].set_ylabel(f"{sensor} ({UNITS[sensor]})")
    axes[0].legend(loc="upper left")
    axes[1].plot(machine["timestamp"], machine["anomaly_score"], lw=0.6, color="purple")
    axes[1].set_ylabel("anomaly score")
    st.pyplot(fig)
    st.write(f"{len(alerts):,} readings flagged for {equipment}.")

# -----------------------------
# 7. Alert Explanation Page
# -----------------------------
elif page == "Alert Explanation":
    if alerts.empty:
        st.info("No alerts for this equipment.")
    else:
        top_alerts = alerts.sort_values("anomaly_score", ascending=False).head(20)
        choice = st.selectbox("Alert", top_alerts["timestamp"].astype(str))
        alert = top_alerts[top_alerts["timestamp"].astype(str) == choice].iloc[0]
        st.metric("Anomaly score", f"{alert['anomaly_score']:.3f}")
        z = pd.DataFrame({"sensor": SENSORS,
                          "value": [round(alert[s], 2) for s in SENSORS],
                          "z_score": [round(alert[f"z_{s}"], 1) for s in SENSORS]})
        z["status"] = np.where(z["z_score"].abs() > Z_LIMIT,
                               np.where(z["z_score"] > 0, "above normal", "below normal"), "normal")
        st.dataframe(z.sort_values("z_score", key=abs, ascending=False), hide_index=True)
        st.bar_chart(z.set_index("sensor")["z_score"])

# -----------------------------
# 8. Image Evidence Page
# -----------------------------
elif page == "Image Evidence":
    st.write("Upload a photo of the equipment, or pick a sample image. "
             "YOLOv8 outlines visible corrosion and estimates how much of the surface is affected.")
    samples = (sorted(IMAGE_FOLDER.glob("*.jp*g")) + sorted(IMAGE_FOLDER.glob("*.png"))
               if IMAGE_FOLDER.exists() else [])
    uploaded = st.file_uploader("Equipment photo", type=["jpg", "jpeg", "png"])
    choice = st.selectbox("Or pick a sample image", ["(none)"] + [p.name for p in samples])
    conf = st.slider("YOLO confidence threshold", 0.10, 0.90, 0.40, 0.05)

    image_bytes = None
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
    elif choice != "(none)":
        image_bytes = (IMAGE_FOLDER / choice).read_bytes()

    if image_bytes:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        left, right = st.columns(2)
        detector = load_yolo()
        if detector is None:
            left.image(image, caption="Inspected image", use_container_width=True)
            right.error("YOLO model not found. Put the trained model at models/best.pt "
                        "in the repository, then reboot the app.")
        else:
            with st.spinner("Detecting corrosion..."):
                boxed, found, coverage = run_yolo(detector, image, conf)
            severity, text = describe_finding(found, coverage)
            left.image(boxed, caption="YOLOv8 corrosion segmentation", use_container_width=True)
            right.subheader("Detection result")
            c1, c2 = right.columns(2)
            c1.metric("Corrosion regions", len(found))
            c2.metric("Surface affected", f"{coverage:.0f}%")
            right.write(f"**Severity:** {severity}")
            right.write(f"**Description:** {text}")
            if not found.empty:
                right.dataframe(found, hide_index=True)

        st.subheader(f"Latest sensor alert for {equipment}")
        if alerts.empty:
            st.info("No sensor alerts for this equipment.")
        else:
            last = alerts.sort_values("timestamp").iloc[-1]
            z = {s: round(last[f"z_{s}"], 1) for s in SENSORS}
            top = max(z, key=lambda k: abs(z[k]))
            st.write(f"{last['timestamp']} · anomaly score {last['anomaly_score']:.3f} · "
                     f"largest deviation: **{top}** (z = {z[top]})")
        st.caption("Image findings are supporting evidence only. "
                   "A technician should confirm on site before any maintenance action.")

    if YOLO_METRICS.exists():
        with st.expander("YOLO model performance"):
            st.json(json.loads(YOLO_METRICS.read_text()))

# -----------------------------
# 9. Document Search Page
# -----------------------------
elif page == "Document Search":
    query = st.text_input("Search maintenance documents", "What causes pump cavitation?")
    if query:
        for _, row in search(query).iterrows():
            with st.expander(f"{row['title']}, p.{row['page']}  (score {row['score']:.2f})"):
                st.write(row["text"])

# -----------------------------
# 10. Maintenance Chatbot Page
# -----------------------------
elif page == "Maintenance Chatbot":
    st.write("Ask a maintenance question. The answer is built from the sensor evidence and "
             "the most relevant passages in the maintenance manuals, with sources.")
    question = st.text_input("Ask a maintenance question",
                             f"Why was {equipment} flagged and what should I check?")
    if st.button("Ask"):
        latest = alerts.sort_values("anomaly_score", ascending=False).head(1)
        deviating = []
        if latest.empty:
            st.write("**Sensor evidence:** no alerts for this equipment.")
        else:
            a = latest.iloc[0]
            deviating = [s for s in SENSORS if abs(a[f"z_{s}"]) > Z_LIMIT]
            details = ", ".join(f"{s} z = {a[f'z_{s}']:.1f}" for s in deviating) or "none above 3"
            st.write(f"**Sensor evidence:** strongest alert at {a['timestamp']}, anomaly score "
                     f"{a['anomaly_score']:.3f}. Deviating sensors: {details}.")

        etype = machine["equipment_type"].iloc[0]
        query = " ".join([question, etype] + deviating)
        passages = search(query)
        answer = summarise_passages(query, passages, [etype] + deviating)

        st.write("**Relevant guidance from the manuals:**")
        if answer:
            st.markdown("\n".join(answer))
        else:
            st.write("No passage matched the question closely. Try more specific terms, "
                     "for example 'pump bearing vibration'.")
        st.write("**Sources:**")
        for r in passages.itertuples():
            st.write(f"- {r.title}, p.{r.page}")
        st.caption("Final maintenance decisions remain with qualified personnel.")

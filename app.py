import base64
import io
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from PIL import Image
import streamlit as st
from sklearn.ensemble import IsolationForest

DATASET = Path(__file__).parent / "dataset"

SENSORS = ["vibration", "temperature", "pressure", "current"]
UNITS = {"vibration": "mm/s", "temperature": "°C", "pressure": "bar", "current": "A"}
OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "llama3.2:3b"
VISION_MODEL = "llava"
IMAGE_FOLDER = DATASET / "images"
YOLO_MODEL = Path(__file__).parent / "models" / "best.pt"
YOLO_METRICS = Path(__file__).parent / "results" / "yolo_metrics.json"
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
# 4b. Image Evidence: YOLO Detector and Vision-Language Model
# -----------------------------
@st.cache_resource
def load_yolo():
    if not YOLO_MODEL.exists():
        return None
    from ultralytics import YOLO
    return YOLO(str(YOLO_MODEL))


def run_yolo(model, image, conf):
    result = model.predict(image, conf=conf, verbose=False)[0]
    boxed = Image.fromarray(result.plot()[:, :, ::-1])
    found = pd.DataFrame([
        {"damage": result.names[int(c)], "confidence": round(float(p), 2)}
        for c, p in zip(result.boxes.cls, result.boxes.conf)
    ], columns=["damage", "confidence"])
    return boxed, found


def describe_with_vlm(image_bytes, found):
    if found.empty:
        context = "An object detector found no corrosion in this image."
    else:
        items = ", ".join(f"{r.damage} ({r.confidence:.2f})" for r in found.itertuples())
        context = f"An object detector found: {items}."
    prompt = (f"You are inspecting a photo of industrial equipment. {context} "
              "Check the image yourself and reply only with JSON using these keys: "
              '"condition" (one of: normal, corrosion, crack_or_surface_defect, leak, other), '
              '"severity" (none, light, moderate or severe), '
              '"description" (one or two sentences on what is visible and where). '
              "Describe only what you can see. If unsure, say so.")
    r = requests.post(f"{OLLAMA_URL}/api/chat", json={
        "model": VISION_MODEL, "format": "json", "stream": False, "options": {"temperature": 0},
        "messages": [{"role": "user", "content": prompt,
                      "images": [base64.b64encode(image_bytes).decode()]}]}, timeout=300)
    return r.json()["message"]["content"]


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
             "YOLO locates visible corrosion, then the vision-language model describes it.")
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

        # Step 1: YOLO detection
        detector = load_yolo()
        found = pd.DataFrame(columns=["damage", "confidence"])
        if detector is None:
            left.image(image, caption="Inspected image", use_container_width=True)
            right.info("YOLO model not found. Train it with scripts/train_yolo_colab.py "
                       "and save it as models/best.pt.")
        else:
            boxed, found = run_yolo(detector, image, conf)
            left.image(boxed, caption="YOLO detections", use_container_width=True)
            right.subheader("1. YOLO detection")
            if found.empty:
                right.write("No corrosion detected above the threshold.")
            else:
                right.dataframe(found, hide_index=True)

        # Step 2: VLM description
        right.subheader("2. Vision-language description")
        try:
            with st.spinner("Describing the image with the vision-language model..."):
                answer = describe_with_vlm(image_bytes, found)
            try:
                finding = json.loads(answer)
                right.metric("Visible condition", str(finding.get("condition", "unknown")).replace("_", " "))
                right.write(f"**Severity:** {finding.get('severity', 'unknown')}")
                right.write(f"**Description:** {finding.get('description', '')}")
            except json.JSONDecodeError:
                right.write(answer)
        except requests.exceptions.ConnectionError:
            right.warning("Ollama is not running, so there is no image description here. "
                          f"Run it locally with: ollama pull {VISION_MODEL}")

        # Step 3: Link to the sensor alert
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
    question = st.text_input("Ask a maintenance question",
                             f"Why was {equipment} flagged and what should I check?")
    if st.button("Ask"):
        latest = alerts.sort_values("anomaly_score", ascending=False).head(1)
        evidence = "No alert."
        if not latest.empty:
            a = latest.iloc[0]
            deviating = [f"{s} z={a[f'z_{s}']:.1f}" for s in SENSORS if abs(a[f"z_{s}"]) > Z_LIMIT]
            evidence = f"Alert at {a['timestamp']}, score {a['anomaly_score']:.3f}. Deviating: {', '.join(deviating) or 'none'}."
        passages = search(question)
        context = "\n\n".join(f"[{r.title}, p.{r.page}] {r.text}" for r in passages.itertuples())
        prompt = (f"Sensor evidence: {evidence}\n\nMaintenance passages:\n{context}\n\nQuestion: {question}\n"
                  "Answer only from the evidence, cite sources in brackets, suggest inspections only, "
                  "and end with: Final maintenance decisions remain with qualified personnel.")
        st.write("**Sensor evidence:**", evidence)
        try:
            r = requests.post(f"{OLLAMA_URL}/api/chat", json={
                "model": CHAT_MODEL, "messages": [{"role": "user", "content": prompt}],
                "stream": False, "options": {"temperature": 0}}, timeout=300)
            st.write("**PetroSense:**", r.json()["message"]["content"])
        except requests.exceptions.ConnectionError:
            st.warning("Ollama is not running, so only the retrieved evidence is shown.")
        st.write("**Sources:**")
        for r in passages.itertuples():
            st.write(f"- {r.title}, p.{r.page}")

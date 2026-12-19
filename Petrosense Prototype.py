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
ROOT = Path(__file__).parent
YOLO_MODEL = next((p for p in [ROOT / "models" / "best.pt", ROOT / "best.pt"] if p.exists()),
                  ROOT / "models" / "best.pt")
YOLO_METRICS = next((p for p in [ROOT / "results" / "yolo_metrics.json", ROOT / "yolo_metrics.json"]
                     if p.exists()), ROOT / "results" / "yolo_metrics.json")
Z_LIMIT = 3
LIKELY_CAUSE = {
    ("vibration", "above"): "bearing wear, misalignment or a loose or damaged valve",
    ("temperature", "above"): "overheating, poor lubrication or cooling problems",
    ("pressure", "below"): "cavitation, a seal leak or a blocked suction line",
    ("pressure", "above"): "a blocked discharge line or a faulty valve",
    ("current", "above"): "an air leak, overload or a motor problem",
    ("current", "below"): "a loss of load, such as a leak or a worn impeller",
}
DAMAGE_WORDS = ["corro", "rust", "deform", "crack", "dent", "leak"]

# -----------------------------
# 1. Page Configuration
# -----------------------------
st.set_page_config(page_title="PetroSense-VRAG", layout="wide")
st.title("PetroSense-VRAG")
st.caption("Evidence-grounded maintenance assistant for pumps and compressors")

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
labels = (results.drop_duplicates("equipment_id").set_index("equipment_id")
          .apply(lambda r: f"{r['equipment_type'].title()}, {r['site']}", axis=1).to_dict())
equipment = st.sidebar.selectbox("Equipment", sorted(labels),
                                 format_func=lambda e: f"{e} ({labels[e]})")
st.sidebar.caption("ID format: PMP = pump, CMP = compressor, then site code and unit number "
                   "(e.g. PMP-KRT-101 = pump no. 101 at Kerteh).")
page = st.sidebar.radio("Page", ["Overview", "Anomaly Monitoring", "Alert Explanation",
                                 "Image Evidence", "Document Search", "Maintenance Chatbot"])
machine = results[results["equipment_id"] == equipment]
alerts = machine[machine["predicted"] == 1]

# -----------------------------
# 4b. Image Evidence: YOLO Corrosion Segmentation
# -----------------------------
@st.cache_resource
def load_yolo_file(path, size, modified):
    from ultralytics import YOLO
    return YOLO(path)


def load_yolo():
    path = YOLO_MODEL if YOLO_MODEL.exists() else next(ROOT.glob("**/*.pt"), None)
    if path is None:
        return None
    info = path.stat()
    return load_yolo_file(str(path), info.st_size, info.st_mtime)


def run_yolo(model, image, damage_conf, equipment_conf):
    result = model.predict(image, conf=min(damage_conf, equipment_conf), verbose=False)[0]

    # Keep each detection only if it passes the threshold for its type
    keep = []
    for i, (c, p) in enumerate(zip(result.boxes.cls, result.boxes.conf)):
        damage = any(w in result.names[int(c)].lower() for w in DAMAGE_WORDS)
        if float(p) >= (damage_conf if damage else equipment_conf):
            keep.append(i)
    if len(keep) < len(result.boxes.cls):
        result = result[keep] if keep else None
    if result is None:
        empty = pd.DataFrame(columns=["detected", "confidence", "type"])
        return image, empty, 0.0

    boxed = Image.fromarray(result.plot()[:, :, ::-1])
    classes = [result.names[int(c)] for c in result.boxes.cls]
    is_damage = [any(w in c.lower() for w in DAMAGE_WORDS) for c in classes]
    found = pd.DataFrame({
        "detected": classes,
        "confidence": [round(float(p), 2) for p in result.boxes.conf],
        "type": ["damage" if d else "equipment" for d in is_damage],
    })

    # Share of the image covered by damage only (pipes and other equipment are not counted)
    h, w = result.orig_shape
    covered = np.zeros((h, w), dtype=bool)
    if result.masks is not None and len(result.masks):
        masks = result.masks.data.cpu().numpy()
        for mask, damage in zip(masks, is_damage):
            if damage:
                covered |= np.array(Image.fromarray(mask.astype(np.uint8)).resize((w, h))) > 0
    else:
        for (x1, y1, x2, y2), damage in zip(result.boxes.xyxy.cpu().numpy().astype(int), is_damage):
            if damage:
                covered[y1:y2, x1:x2] = True
    return boxed, found, float(covered.mean()) * 100


def describe_finding(found, coverage):
    damage = found[found["type"] == "damage"]
    if damage.empty:
        return "none", "No visible damage was detected above the confidence threshold."
    if coverage < 1:
        severity = "minimal"
    elif coverage < 10:
        severity = "light"
    elif coverage < 30:
        severity = "moderate"
    else:
        severity = "severe"
    kinds = ", ".join(f"{n} {k}" for k, n in damage["detected"].value_counts().items())
    text = (f"Detected {kinds}, covering about {coverage:.0f}% of the image "
            f"(highest confidence {damage['confidence'].max():.2f}). "
            f"The visible damage is classed as {severity}.")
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
    st.subheader("How it works")
    st.markdown(
        "- **Anomaly Monitoring:** Isolation Forest learns how each pump and compressor normally runs "
        "and flags sensor readings that look unusual.\n"
        "- **Alert Explanation:** compares each flagged reading with normal running (z-score) to show "
        "which sensor caused the alert and what may be wrong.\n"
        "- **Image Evidence:** YOLOv8 finds visible corrosion and deformation in equipment photos and "
        "estimates how much of the surface is affected.\n"
        "- **Document Search:** finds the most relevant passages in maintenance manuals for a question.\n"
        "- **Maintenance Chatbot:** combines the sensor evidence with manual passages into an answer, "
        "with the source of each statement.\n\n"
        "Select a machine in the sidebar first. All pages then show results for that machine."
    )
    summary = (results.groupby(["equipment_id", "equipment_type", "site"])
               .agg(readings=("predicted", "size"), alerts=("predicted", "sum"))
               .reset_index())
    c1, c2, c3 = st.columns(3)
    c1.metric("Equipment monitored", summary["equipment_id"].nunique())
    c2.metric("Readings analysed", f"{len(results):,}")
    c3.metric("Readings flagged", f"{int(results['predicted'].sum()):,}")
    st.subheader("Alerts by equipment")
    summary["alert_rate_%"] = (summary["alerts"] / summary["readings"] * 100).round(1)
    st.dataframe(summary.rename(columns={"equipment_id": "equipment ID", "equipment_type": "type"}),
                 use_container_width=True, hide_index=True)
    worst = summary.sort_values("alerts", ascending=False).iloc[0]
    st.info(f"**What this shows:** {worst['equipment_id']} ({worst['equipment_type']} at {worst['site']}) has the most flagged "
            f"readings ({int(worst['alerts']):,}, {worst['alert_rate_%']}% of its readings), so it should be "
            "checked first. A higher alert rate means the machine spent more time running abnormally.")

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
    st.write(f"{len(alerts):,} readings flagged for {equipment} ({labels[equipment]}).")
    if alerts.empty:
        st.info("**What this shows:** no readings were flagged, so this machine ran within its normal range.")
    else:
        st.info(f"**What this shows:** the top chart is the {sensor} reading over time, and red dots are "
                "readings flagged as abnormal. The bottom chart is the anomaly score: the higher it is, "
                "the more unusual the reading. Clusters of red dots that last for hours point to a developing "
                f"fault. Alerts for this machine run from {alerts['timestamp'].min():%d %b %H:%M} "
                f"to {alerts['timestamp'].max():%d %b %H:%M}.")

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
        top = z.loc[z["z_score"].abs().idxmax()]
        direction = "above" if top["z_score"] > 0 else "below"
        if abs(top["z_score"]) > Z_LIMIT:
            cause = LIKELY_CAUSE.get((top["sensor"], direction), "an abnormal operating condition")
            st.info(f"**What this shows:** this alert is mainly caused by **{top['sensor']}**, which is "
                    f"{abs(top['z_score']):.1f} standard deviations {direction} normal. This pattern is often "
                    f"linked to {cause}. A z-score beyond ±3 is treated as abnormal. Use this as a starting "
                    "point for inspection, not as a confirmed diagnosis.")
        else:
            st.info("**What this shows:** no single sensor is beyond ±3 standard deviations, so the alert "
                    "comes from a combination of small changes or from the rolling trend features.")

# -----------------------------
# 8. Image Evidence Page
# -----------------------------
elif page == "Image Evidence":
    st.write("Upload a photo of the equipment. "
             "YOLOv8 detects visible corrosion and deformation and estimates how much of the surface is affected.")
    uploaded = st.file_uploader("Equipment photo", type=["jpg", "jpeg", "png"])
    c1, c2 = st.columns(2)
    damage_conf = c1.slider("Damage threshold (corrosion, deformation)", 0.05, 0.90, 0.20, 0.05)
    equipment_conf = c2.slider("Equipment threshold (pipes)", 0.05, 0.90, 0.40, 0.05)

    image_bytes = uploaded.getvalue() if uploaded is not None else None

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
                boxed, found, coverage = run_yolo(detector, image, damage_conf, equipment_conf)
            severity, text = describe_finding(found, coverage)
            left.image(boxed, caption="YOLOv8 detection result", use_container_width=True)
            left.caption("Model classes: " + ", ".join(detector.names.values()))
            right.subheader("Detection result")
            c1, c2 = right.columns(2)
            c1.metric("Damage regions", int((found["type"] == "damage").sum()))
            c2.metric("Surface affected", f"{coverage:.0f}%")
            right.write(f"**Severity:** {severity}")
            right.write(f"**Description:** {text}")
            if not found.empty:
                right.dataframe(found, hide_index=True)
            right.info("**What this shows:** each box marks an area the model recognises, with its "
                       "confidence (0–1). Only corrosion and deformation count as damage. Severity is based "
                       "on the damaged share of the image: minimal under 1%, light 1–10%, moderate 10–30%, "
                       "severe over 30%. "
                       "The damage threshold is set lower than the equipment threshold because missing damage "
                       "is more costly than a false alarm. Lower it to see weaker detections.")

        st.subheader(f"Latest sensor alert for {equipment} ({labels[equipment]})")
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
    st.info("**What this shows:** the five manual passages that best match your words (BM25 keyword "
            "search). A higher score means a closer match. Click a result to read the passage and its page.")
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
                             f"Why was {equipment} ({labels[equipment]}) flagged and what should I check?")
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
        st.info("**What this shows:** the sensor evidence explains what happened to the machine, and "
                "the guidance lists manual sentences that match the question and the deviating sensors, "
                "each with its source page so it can be checked.")
        st.caption("Final maintenance decisions remain with qualified personnel.")


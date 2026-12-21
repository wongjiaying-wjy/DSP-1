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
# 3. Hybrid Document Search (BM25 + FAISS)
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


EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60


@st.cache_resource(show_spinner="Loading the semantic search model (first run only)...")
def load_embedder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBED_MODEL, device="cpu")
    except Exception:
        return None


@st.cache_resource(show_spinner="Indexing the maintenance manuals (first run only)...")
def embed_chunks(texts):
    model = load_embedder()
    if model is None:
        return None
    return model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def embed(texts):
    return load_embedder().encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


chunk_vectors = embed_chunks(tuple(chunks["text"]))


@st.cache_resource(show_spinner="Building the FAISS vector index (first run only)...")
def build_vector_index(vectors):
    try:
        import faiss
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype="float32"))
        return index
    except Exception:
        return None


vector_index = build_vector_index(chunk_vectors) if chunk_vectors is not None else None
vector_store = "FAISS" if vector_index is not None else "NumPy"


def dense_scores(query):
    q = np.ascontiguousarray(embed([query]), dtype="float32")
    if vector_index is not None:
        sims, ids = vector_index.search(q, vector_index.ntotal)
        scores = np.empty(len(chunks))
        scores[ids[0]] = sims[0]
        return scores
    return chunk_vectors @ q[0]


def bm25_scores(query, k1=1.5, b=0.75):
    scores = np.zeros(len(counts))
    for word in set(tokenize(query)):
        if word not in idf:
            continue
        for i, c in enumerate(counts):
            tf = c.get(word, 0)
            if tf:
                scores[i] += idf[word] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / lengths.mean()))
    return scores


STRONG_JUNK = r"ISBN|Author:|Published:|P\.\s?O\. Box|Phone:|Fax:|Tel(?:ephone)?:|E-?mail:"
WEAK_JUNK = r"Tip Sheet|Information Center|www\.|Web site|Website|For more information|available from|Contact"
junk_chunks = (chunks["text"].str.contains(STRONG_JUNK, case=False, regex=True)
               | (chunks["text"].str.count(f"(?i){WEAK_JUNK}") >= 2)).to_numpy()


def search(query, top_k=5, equipment_types=None):
    allowed = (chunks["equipment_type"].isin(equipment_types).to_numpy()
               if equipment_types else np.ones(len(chunks), dtype=bool))
    allowed = allowed & ~junk_chunks
    keyword = np.where(allowed, bm25_scores(query), -np.inf)
    if chunk_vectors is None:
        top = np.argsort(-keyword)[:top_k]
        return chunks.iloc[top].assign(score=keyword[top], method="BM25")

    semantic = np.where(allowed, dense_scores(query), -np.inf)
    fused = np.zeros(len(chunks))
    for scores in (keyword, semantic):
        order = np.argsort(-scores)[:50]
        fused[order] += 1 / (RRF_K + np.arange(1, len(order) + 1))
    fused[~allowed] = 0
    top = np.argsort(-fused)[:top_k]
    return chunks.iloc[top].assign(score=fused[top], similarity=semantic[top], method="Hybrid",
                                   index="FAISS" if vector_index is not None else "NumPy")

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
# 5. Image Detection (YOLO)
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


# -----------------------------
# 6. Chatbot Answer Helpers
# -----------------------------
STOPWORDS = set("""a an the and or of to in on for with is are was were be do does you your i it this that
what how when why which who if at by from as during can should would could my our their its
there then than so not no any all also into out up down about over""".split())
PUMP_WORDS = {"pump", "pumps", "impeller", "seal", "seals", "cavitation", "suction", "packing", "flow"}
COMPRESSOR_WORDS = {"compressor", "compressors", "air", "compressed", "receiver", "dryer"}
GENERIC_WORDS = {"pump", "pumps", "pumping", "flow", "system", "systems", "compressor", "compressors",
                 "air", "compressed", "energy", "equipment", "motor", "motors", "check", "does", "runs"}
ALERT_WORDS = {"flagged", "alert", "alarm", "anomaly", "why"}


def content_words(text):
    return {w for w in tokenize(text) if w not in STOPWORDS and len(w) > 2}


def question_equipment(question, default_type):
    words = set(tokenize(question))
    pump, comp = len(words & PUMP_WORDS), len(words & COMPRESSOR_WORDS)
    if pump > comp:
        return "pump"
    if comp > pump:
        return "compressor"
    return default_type


def split_question(question):
    raw = re.split(r"\?|;|\u2014|--|\s(?=and (?:what|how|why)\b)", question)
    raw = [re.sub(r"^and\s+", "", p.strip(" ,.-")) for p in raw]
    parts = []
    for p in raw:
        if not p:
            continue
        if len(content_words(p)) >= 3 or not parts:
            parts.append(p)
        else:
            parts[-1] = f"{parts[-1]}, and {p}"
    return parts or [question]


SAFETY_PATTERN = re.compile(r"permit to work|\bptw\b|lock-?out|tag-?out|\bloto\b|isolat|confined space|"
                            r"hot work|\bh2s\b|hydrogen sulphide|hydrogen sulfide|\bsour\b|gas test|"
                            r"flammable|explosive atmosphere", re.I)


STANDARD_PATTERN = re.compile(r"\b(?:API|ISO|ASME|ANSI|IEC|NFPA|OSHA|MS|BS|EN)\s?\d+[A-Z]?\b")
SCHEDULE_PATTERN = re.compile(r"\b(?:daily|weekly|monthly|quarterly|yearly|annual(?:ly)?)\b", re.I)


def missing_terms(part, etype, found):
    keep = chunks["equipment_type"].isin([etype, "motor", "general"]).to_numpy() & ~junk_chunks
    docs = " ".join(chunks[keep]["text"]).lower()
    gaps = [m for m in dict.fromkeys(STANDARD_PATTERN.findall(part))
            if re.sub(r"\s", "", m.lower()) not in docs.replace(" ", "")]
    asked = SCHEDULE_PATTERN.findall(part)
    if asked and not any(SCHEDULE_PATTERN.search(sentence) for sentence, _ in found):
        gaps.append(" / ".join(dict.fromkeys(a.lower() for a in asked)) + " schedule")
    return gaps


MIN_SIMILARITY = 0.35

SYMPTOM_TERMS = {
    r"no flow|not (?:deliver|pump)|low flow|reduced flow|loss of flow|no discharge":
        "primed prime priming air leakage deadheading closed valves clog impeller wear ring suction",
    r"seal (?:fail|leak|wear)|mechanical seal|leak(?:ing|age)? (?:at|from) the seal":
        "seal leakage packing mechanical seals shaft deflection replace",
    r"vibrat": "bearing wear misalignment vibration analysis imbalance looseness",
    r"overheat|hot|high temperature": "temperature lubrication cooling bearing overload",
    r"cavitat|noisy|rattl": "cavitation suction pressure NPSH vapour bubbles impeller damage",
    r"air leak|pressure drop|losing pressure": "leaks joints connections leak detection ultrasonic pressure drop",
    r"high current|overload|trip": "motor overload current amperage load",
    r"corro|rust|pitting|erosion": "corrosion corrosive erosion pitting materials chemical wear degrade",
    r"\bchecks?\b|inspect|walk-?down|before shutting|shut(?:ting)? (?:it )?down|operator|warning signs?|early signs?":
        "check leakage packing bearing noises temperature vibration lubrication inspect",
}

NOT_GUIDANCE = re.compile(r"seminar|course|training|workshop|webinar|conference|www\.|http|e-?mail|phone|"
                          r"fax|contact|publication|sourcebook|copyright|isbn|offers|nationwide|"
                          r"\bfor more information|available from", re.I)


def is_garbled(sentence):
    words = sentence.split()
    capitals = sum(w[:1].isupper() for w in words[1:]) / max(len(words) - 1, 1)
    return bool(re.search(r"[a-z][A-Z][a-z]|\bFigure \d|\bTable \d", sentence)) or capitals > 0.4


def key_sentence(query, text):
    sentences = [" ".join(x.split()) for x in re.split(r"(?<=[.!?])\s+", str(text))]
    sentences = [x for x in sentences if 40 < len(x) < 400 and x[0].isupper() and x[-1] in ".!" and not is_garbled(x)
                 and not x.endswith("?") and not NOT_GUIDANCE.search(x)]
    if not sentences:
        return None
    if vector_index is not None:
        sims = embed(sentences) @ embed([query])[0]
        return sentences[int(np.argmax(sims))]
    terms = content_words(query) - GENERIC_WORDS
    return max(sentences, key=lambda x: sum(idf.get(w, 0) for w in content_words(x) & terms))


def expand_terms(text):
    extra = []
    for pattern, terms in SYMPTOM_TERMS.items():
        if re.search(pattern, text, flags=re.I):
            extra += terms.split()
    return extra


def answer_part(part, etype, extra_terms, used, per_part=3):
    if not set(tokenize(part)) & ALERT_WORDS:
        extra_terms = []
    extra_terms = list(extra_terms) + expand_terms(part)
    query = " ".join([part] + extra_terms)
    passages = search(query, top_k=8, equipment_types=[etype, "motor", "general"])
    candidates = []
    for r in passages.itertuples():
        for sentence in re.split(r"(?<=[.!?])\s+", str(r.text)):
            sentence = " ".join(sentence.split())
            if (sentence.endswith("?") or not 40 < len(sentence) < 350
                    or len(content_words(sentence)) < 5 or NOT_GUIDANCE.search(sentence)
                    or is_garbled(sentence) or not sentence[0].isupper() or sentence[-1] not in ".!"):
                continue
            candidates.append((sentence, f"{r.title}, p.{r.page}"))
    if not candidates:
        return []

    ranked = []
    if chunk_vectors is not None:
        sims = embed([s for s, _ in candidates]) @ embed([query])[0]
        key_terms = (content_words(part) | set(extra_terms)) - GENERIC_WORDS
        ranked = sorted(zip(sims, candidates), key=lambda x: -x[0])
        ranked = [(score, c) for score, c in ranked
                  if score >= MIN_SIMILARITY and content_words(c[0]) & key_terms]
    if not ranked:
        own = content_words(part) - GENERIC_WORDS
        terms = own | (set(extra_terms) - GENERIC_WORDS)
        ranked = []
        for c in candidates:
            overlap = (content_words(c[0]) - GENERIC_WORDS) & terms
            if len(overlap) >= 2:
                ranked.append((sum(idf.get(w, 0) * (2 if w in own else 1) for w in overlap), c))
        ranked.sort(key=lambda x: -x[0])

    chosen = []
    for _, (sentence, source) in ranked:
        key = sentence.lower()
        if not any(key in u.lower() or u.lower() in key for u in used):
            used.add(sentence)
            chosen.append((sentence, source))
        if len(chosen) == per_part:
            break
    return chosen


# -----------------------------
# 7. Overview Page
# -----------------------------
if page == "Overview":
    summary = (results.groupby(["equipment_id", "equipment_type", "site"])
               .agg(readings=("predicted", "size"), alerts=("predicted", "sum"))
               .reset_index())
    summary["alert_rate_%"] = (summary["alerts"] / summary["readings"] * 100).round(1)
    worst = summary.sort_values("alerts", ascending=False).iloc[0]

    st.header("Overview")
    st.info(f"**What this shows:** how often each machine produced alerts during the monitoring period. "
            f"**{worst['equipment_id']}** ({worst['equipment_type']} at {worst['site']}) has the most alerts "
            f"({int(worst['alerts']):,}, or {worst['alert_rate_%']}% of its readings), so it should be checked "
            "first. A higher alert rate means the machine spent more time running abnormally.")

    st.subheader("How it works")
    st.markdown(
        "- **Anomaly Monitoring:** Isolation Forest learns how each pump and compressor normally runs "
        "and flags sensor readings that look unusual.\n"
        "- **Alert Explanation:** compares each flagged reading with normal running (z-score) to show "
        "which sensor caused the alert and what may be wrong.\n"
        "- **Image Evidence:** YOLOv8 finds visible corrosion and deformation in equipment photos and "
        "estimates how much of the surface is affected.\n"
        "- **Document Search:** finds the most relevant passages in maintenance manuals for a question.\n"
        "- **Maintenance Chatbot:** combines the machine's sensor evidence with manual passages into an "
        "answer, with the source of each statement.\n\n"
        "Select a machine in the sidebar first. The monitoring, explanation, image and chatbot pages then "
        "show results for that machine."
    )

    st.subheader("What is an alert?")
    st.markdown(
        "1. **Each machine records a reading every 10 minutes**, with four values: vibration, "
        "temperature, pressure and motor current. That is 144 readings a day per machine.\n"
        "2. **The model learns what normal looks like** from the first 7 days of normal running.\n"
        "3. **Every new reading gets an anomaly score.** The more unusual the reading compared with "
        "normal, the higher the score.\n"
        "4. **A reading becomes an alert** when its score is higher than 99% of the normal readings.\n\n"
        "One alert is one abnormal 10-minute reading, not one breakdown. A fault that lasts 10 hours "
        "can produce around 60 alerts in a row. An alert means *something is unusual here*. It is a "
        "signal of where to look, not a confirmed fault: about 9 in 10 alerts match a real fault, and "
        "the final decision stays with a technician."
    )

    st.subheader("Alerts by equipment")
    c1, c2, c3 = st.columns(3)
    c1.metric("Equipment monitored", summary["equipment_id"].nunique())
    c2.metric("Readings analysed", f"{len(results):,}")
    c3.metric("Readings flagged as alerts", f"{int(results['predicted'].sum()):,}")
    st.dataframe(summary.rename(columns={"equipment_id": "equipment ID", "equipment_type": "type",
                                         "readings": "readings (10-min)", "alerts": "alerts"}),
                 use_container_width=True, hide_index=True)

# -----------------------------
# 8. Anomaly Monitoring Page
# -----------------------------
elif page == "Anomaly Monitoring":
    st.header(f"Anomaly Monitoring: {equipment} ({labels[equipment]})")
    if alerts.empty:
        st.info("**What this shows:** no readings were flagged, so this machine ran within its normal range.")
    else:
        st.info(f"**What this shows:** each point on the charts is one 10-minute reading. "
                f"**{len(alerts):,} readings** were flagged as alerts, between "
                f"{alerts['timestamp'].min():%d %b %H:%M} and {alerts['timestamp'].max():%d %b %H:%M}.\n\n"
                "- **Top chart:** the selected sensor over time. **Red dots** are readings flagged as alerts.\n"
                "- **Bottom chart:** the anomaly score of each reading. The higher the line, the more unusual "
                "the reading. Readings above the model's threshold become alerts.\n\n"
                "A single red dot can be a short spike or a false alarm. A **long cluster of red dots** lasting "
                "several hours points to a developing fault. Sharp drops to low values are times when the "
                "machine was idle and are not monitored.")
    sensor = st.selectbox("Sensor", SENSORS)
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    axes[0].plot(machine["timestamp"], machine[sensor], lw=0.6)
    axes[0].scatter(alerts["timestamp"], alerts[sensor], color="red", s=6, label="alert")
    axes[0].set_ylabel(f"{sensor} ({UNITS[sensor]})")
    axes[0].legend(loc="upper left")
    axes[1].plot(machine["timestamp"], machine["anomaly_score"], lw=0.6, color="purple")
    axes[1].set_ylabel("anomaly score")
    st.pyplot(fig)

# -----------------------------
# 9. Alert Explanation Page
# -----------------------------
elif page == "Alert Explanation":
    st.header(f"Alert Explanation: {equipment} ({labels[equipment]})")
    if alerts.empty:
        st.info("**What this shows:** no alerts were raised for this machine, so there is nothing to explain.")
    else:
        top_alerts = alerts.sort_values("anomaly_score", ascending=False).head(20)
        choice = st.selectbox("Alert (the 20 most unusual readings, highest score first)",
                              top_alerts["timestamp"].astype(str))
        alert = top_alerts[top_alerts["timestamp"].astype(str) == choice].iloc[0]
        z = pd.DataFrame({"sensor": SENSORS,
                          "value": [round(alert[s], 2) for s in SENSORS],
                          "z_score": [round(alert[f"z_{s}"], 1) for s in SENSORS]})
        z["status"] = np.where(z["z_score"].abs() > Z_LIMIT,
                               np.where(z["z_score"] > 0, "above normal", "below normal"), "normal")
        top = z.loc[z["z_score"].abs().idxmax()]
        direction = "above" if top["z_score"] > 0 else "below"
        how_to_read = ("\n\n**How to read it:** the **z-score** shows how far each sensor is from its normal "
                       "level, in standard deviations. Between -3 and +3 is normal. A positive value means "
                       "higher than normal and a negative value means lower. The further from 0, the more "
                       "abnormal. Use this as a starting point for inspection, not a confirmed diagnosis.")
        if abs(top["z_score"]) > Z_LIMIT:
            cause = LIKELY_CAUSE.get((top["sensor"], direction), "an abnormal operating condition")
            st.info(f"**What this shows:** the alert at {choice} is mainly caused by **{top['sensor']}**, "
                    f"which is {abs(top['z_score']):.1f} standard deviations {direction} normal. This pattern is "
                    f"often linked to {cause}." + how_to_read)
        else:
            st.info("**What this shows:** no single sensor is beyond ±3 standard deviations, so this alert "
                    "comes from a combination of small changes or from the rolling trend features." + how_to_read)
        st.metric("Anomaly score", f"{alert['anomaly_score']:.3f}")
        st.dataframe(z.sort_values("z_score", key=abs, ascending=False), hide_index=True)
        st.bar_chart(z.set_index("sensor")["z_score"])

# -----------------------------
# 10. Image Evidence Page
# -----------------------------
elif page == "Image Evidence":
    st.header(f"Image Evidence: {equipment} ({labels[equipment]})")
    st.info("**What this shows:** upload a photo of this machine or its connected piping. YOLOv8 detects "
            "visible **corrosion**, **deformation** and **gas pipelines**, and estimates how much of the "
            "surface is damaged.\n\n"
            "- Each box marks an area the model recognises, with its confidence from 0 to 1.\n"
            "- Only corrosion and deformation count as damage. Pipelines are shown as equipment.\n"
            "- **Severity** is based on the damaged share of the image: minimal under 1%, light 1–10%, "
            "moderate 10–30%, severe over 30%.\n"
            "- The damage threshold (0.20) is lower than the equipment threshold (0.40) because missing "
            "damage is more costly than a false alarm. Lower a threshold to see weaker detections.\n"
            "- Tick the confirmation box to show the result next to this machine's latest sensor alert.")
    uploaded = st.file_uploader("Equipment photo", type=["jpg", "jpeg", "png"])
    confirmed = st.checkbox(f"This photo is of {equipment} ({labels[equipment]}) or its connected piping")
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

        if not confirmed:
            st.warning(f"The detection is shown but **not linked to {equipment}**, because the photo has not "
                       f"been confirmed as this machine. Tick the box above to compare it with "
                       f"{equipment}'s sensor alert.")
        else:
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
# 11. Document Search Page
# -----------------------------
elif page == "Document Search":
    st.header("Document Search")
    if chunk_vectors is not None:
        st.info("**What this shows:** the five manual passages that best answer your question, closest match "
                "first. Each result shows its most relevant sentence, with the full passage underneath.\n\n"
                "The search combines **keyword search** (BM25), which finds exact terms, with **semantic "
                f"search** ({vector_store} vector index), which finds passages with the same meaning in "
                "different words. The two rankings are merged with Reciprocal Rank Fusion. This page searches "
                "all manuals and is not linked to the machine selected in the sidebar.")
    else:
        st.info("**What this shows:** the five manual passages that best match your words (BM25 keyword "
                "search), closest match first. Semantic search is not available, so passages must share "
                "words with the question.")
    c1, c2 = st.columns([3, 1])
    query = c1.text_input("Search maintenance documents", "What causes pump cavitation?")
    scope = c2.selectbox("Manuals", ["All", "Pump", "Compressor"])
    c2_scope = scope
    if scope == "All":
        scope = {"pump": "Pump", "compressor": "Compressor"}.get(question_equipment(query, None), "All")
    types = {"All": None, "Pump": ["pump", "motor", "general"], "Compressor": ["compressor", "motor", "general"]}[scope]
    if query:
        if scope != c2_scope:
            st.caption(f"Searching the {scope.lower()} manuals, based on your question.")
        expanded_query = " ".join([query] + expand_terms(query))
        results_found = search(expanded_query, top_k=15, equipment_types=types)
        results_found = results_found.drop_duplicates(["title", "page"]).head(5)
        method = results_found["method"].iloc[0]
        for rank, (_, row) in enumerate(results_found.iterrows(), start=1):
            best = key_sentence(expanded_query, row["text"])
            st.markdown(f"**{rank}. {row['title']}, p.{row['page']}**")
            if best:
                st.markdown(f"> {best}")
            with st.expander("Show full passage"):
                st.write(row["text"])

# -----------------------------
# 12. Maintenance Chatbot Page
# -----------------------------
elif page == "Maintenance Chatbot":
    selected_type = machine["equipment_type"].iloc[0]
    st.header(f"Maintenance Chatbot: {equipment} ({labels[equipment]})")
    st.info(f"**What this shows:** answers to maintenance questions about **{equipment}**.\n\n"
            "- **Sensor evidence:** this machine's strongest alert and the sensors that caused it.\n"
            f"- **Guidance:** sentences from the {selected_type} manuals that answer each part of your "
            "question, each with its source page so it can be checked.\n"
            "- If the manuals do not cover something, the answer says so. Safety procedures such as Permit "
            "to Work or Lockout/Tagout are never answered from the manuals.\n\n"
            "Change the machine in the sidebar to ask about another machine.")
    question = st.text_input("Ask a maintenance question",
                             f"Why was {equipment} ({labels[equipment]}) flagged and what should I check?")
    ask = st.button("Ask")
    asked_type = question_equipment(question, None)
    if ask and asked_type and asked_type != selected_type:
        st.warning(f"Your question is about a **{asked_type}**, but **{equipment}** is a {selected_type}. "
                   f"Select a {asked_type} in the sidebar so the sensor evidence and manuals match, then ask again.")
        ask = False
    if ask:
        latest = alerts.sort_values("anomaly_score", ascending=False).head(1)
        deviating, dev_sensors, dev_z = [], [], {}
        if latest.empty:
            st.write("**Sensor evidence:** no alerts for this equipment.")
        else:
            a = latest.iloc[0]
            deviating = [s for s in SENSORS if abs(a[f"z_{s}"]) > Z_LIMIT]
            dev_sensors = sorted(deviating, key=lambda s: -abs(a[f"z_{s}"]))
            dev_z = {s: a[f"z_{s}"] for s in dev_sensors}
            details = ", ".join(f"{s} z = {a[f'z_{s}']:.1f}" for s in deviating) or "none above 3"
            for s in deviating:
                cause = LIKELY_CAUSE.get((s, "above" if a[f"z_{s}"] > 0 else "below"), "")
                deviating = deviating + [w for w in content_words(cause) if w not in deviating]
            st.write(f"**Sensor evidence:** strongest alert at {a['timestamp']}, anomaly score "
                     f"{a['anomaly_score']:.3f}. Deviating sensors: {details}.")

        etype = selected_type

        used, sources = set(), []
        st.write("**Relevant guidance from the manuals:**")
        machine_text = re.compile(rf"{re.escape(equipment)}|\(?{re.escape(labels[equipment])}\)?", re.I)
        parts = split_question(question)
        topic = " ".join(sorted(content_words(machine_text.sub(" ", parts[0])) - GENERIC_WORDS))
        for i, part in enumerate(parts):
            st.markdown(f"*{part}?*")
            if SAFETY_PATTERN.search(part):
                st.warning("**Safety-critical procedure.** The manuals in this system do not contain Permit to "
                           "Work, isolation or Lockout/Tagout procedures, so no steps are given here. Follow your "
                           "site's approved PTW and isolation procedures, gas testing requirements and DOSH "
                           "regulations, and get authorisation from the area authority before any work starts.")
                continue
            clean = " ".join(machine_text.sub(" ", part).split())
            symptoms = [p for p in list(SYMPTOM_TERMS)[:-1] if re.search(p, clean, flags=re.I)]
            if set(tokenize(clean)) & ALERT_WORDS and not symptoms and dev_sensors:
                any_found = False
                for s in dev_sensors[:2]:
                    level = "high" if dev_z[s] > 0 else "low"
                    cause = LIKELY_CAUSE.get((s, "above" if dev_z[s] > 0 else "below"), "")
                    found = answer_part(f"{etype} {level} {s} {cause}", etype, [], used, per_part=2)
                    if found:
                        any_found = True
                        st.markdown(f"**{level.capitalize()} {s}** (z = {dev_z[s]:.1f}), possible {cause}:")
                        st.markdown("\n".join(f"- {sentence} [{source}]" for sentence, source in found))
                        for _, src in found:
                            if src not in sources:
                                sources.append(src)
                if not any_found:
                    st.markdown(f"- The {etype} manuals do not cover these readings directly. Check the "
                                "manufacturer's troubleshooting guide or ask a senior technician.")
                continue
            search_text = clean if i == 0 else f"{clean} {topic}"
            found = answer_part(search_text, etype, deviating, used)
            gaps = missing_terms(part, etype, found)
            if gaps:
                st.caption("Not found in the manuals: " + ", ".join(gaps) +
                           ". The guidance below is general and does not cover these.")
            if found:
                st.markdown("\n".join(f"- {sentence} [{source}]" for sentence, source in found))
                for _, src in found:
                    if src not in sources:
                        sources.append(src)
            else:
                st.markdown(f"- The {etype} manuals do not cover this directly. Check the "
                            "manufacturer's troubleshooting guide or ask a senior technician.")
        if sources:
            st.write("**Sources:**")
            for src in sources:
                st.write(f"- {src}")
        st.caption("Final maintenance decisions remain with qualified personnel.")

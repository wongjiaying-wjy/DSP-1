import re

import numpy as np
import pandas as pd
import requests
from pypdf import PdfReader

from config import DATASETS, PROCESSED

# -----------------------------
# 1. Settings
# -----------------------------
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
MIN_PAGE_CHARS = 100

DOCUMENTS = [
    {"file": "pump.pdf", "title": "Pumping Systems Sourcebook (US DOE)",
     "equipment_type": "pump", "doc_type": "guidebook"},
    {"file": "compressed_air_sourcebook.pdf", "title": "Compressed Air Systems Sourcebook (US DOE)",
     "equipment_type": "compressor", "doc_type": "guidebook"},
    {"file": "ST_compressed_air.pdf", "title": "Suruhanjaya Tenaga Guideline: Compressed Air",
     "equipment_type": "compressor", "doc_type": "guideline"},
    {"file": "ST_motors_drives.pdf", "title": "Suruhanjaya Tenaga Guideline: Motors and Drives",
     "equipment_type": "motor", "doc_type": "guideline"},
]

# -----------------------------
# 2. Read PDFs Page by Page
# -----------------------------
pages = []
for doc in DOCUMENTS:
    path = DATASETS / doc["file"]
    if not path.exists():
        print("Missing:", path)
        continue
    reader = PdfReader(path)
    for number, page in enumerate(reader.pages, start=1):
        pages.append({**doc, "page": number, "text": page.extract_text() or ""})
    print(f"{doc['file']}: {len(reader.pages)} pages")

print("Total pages read:", len(pages))

# -----------------------------
# 3. Clean Text
# -----------------------------
def clean_text(text):
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


for p in pages:
    p["text"] = clean_text(p["text"])

pages = [p for p in pages if len(p["text"]) >= MIN_PAGE_CHARS]
print("Pages kept after cleaning:", len(pages))

# -----------------------------
# 4. Split into Chunks
# -----------------------------
def split_into_chunks(text, size, overlap):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


rows = []
for p in pages:
    for piece in split_into_chunks(p["text"], CHUNK_SIZE, CHUNK_OVERLAP):
        rows.append({
            "chunk_id": len(rows),
            "title": p["title"],
            "file": p["file"],
            "page": p["page"],
            "equipment_type": p["equipment_type"],
            "doc_type": p["doc_type"],
            "text": piece,
        })

chunks = pd.DataFrame(rows)
print("Total chunks:", len(chunks))
print(chunks.groupby("file").size().rename("chunks"))

# -----------------------------
# 5. Create Embeddings
# -----------------------------
def embed(texts):
    response = requests.post(f"{OLLAMA_URL}/api/embed",
                             json={"model": EMBED_MODEL, "input": texts}, timeout=300)
    response.raise_for_status()
    return response.json()["embeddings"]


vectors = []
batch_size = 32
for i in range(0, len(chunks), batch_size):
    batch = chunks["text"].iloc[i:i + batch_size].tolist()
    vectors.extend(embed(batch))
    print(f"Embedded {min(i + batch_size, len(chunks))}/{len(chunks)}")

vectors = np.array(vectors, dtype="float32")
vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
print("Embedding matrix:", vectors.shape)

# -----------------------------
# 6. Save Knowledge Base
# -----------------------------
chunks.to_csv(PROCESSED / "knowledge_chunks.csv", index=False)
np.save(PROCESSED / "knowledge_embeddings.npy", vectors)
print("Saved knowledge_chunks.csv and knowledge_embeddings.npy to", PROCESSED)

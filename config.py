from pathlib import Path

# -----------------------------
# 1. Folder Paths
# -----------------------------
ROOT = Path(__file__).parent
DATASETS = ROOT.parent / "datasets"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for folder in (PROCESSED, REPORTS, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)

# -----------------------------
# 2. Equipment Register
# -----------------------------
EQUIPMENT = [
    {"equipment_id": "PMP-KRT-101", "equipment_type": "pump",       "site": "Kerteh"},
    {"equipment_id": "PMP-KRT-102", "equipment_type": "pump",       "site": "Kerteh"},
    {"equipment_id": "PMP-PGR-201", "equipment_type": "pump",       "site": "Pengerang"},
    {"equipment_id": "CMP-BTU-301", "equipment_type": "compressor", "site": "Bintulu"},
    {"equipment_id": "CMP-LBN-401", "equipment_type": "compressor", "site": "Labuan"},
    {"equipment_id": "CMP-MRI-501", "equipment_type": "compressor", "site": "Miri"},
]
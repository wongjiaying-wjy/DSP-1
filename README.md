# PetroSense-VRAG — Oil & Gas Equipment Anomaly Analytics with Evidence-Grounded Maintenance Assistance

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Anomaly Detection](https://img.shields.io/badge/ML-Isolation%20Forest-00A86B)
![Computer Vision](https://img.shields.io/badge/CV-YOLOv8%20%2B%20VLM-6A5ACD)
![RAG](https://img.shields.io/badge/RAG-BM25%20%2B%20Dense%20%2B%20RRF-orange)

**PetroSense-VRAG** is a final-year Data Science Project (DSP) prototype that combines sensor anomaly detection, image evidence and document retrieval to support maintenance decisions for pumps and compressors in the Malaysian oil and gas industry. Isolation Forest flags abnormal sensor behaviour, z-score feature deviation shows which sensor caused the alert, YOLOv8 and a vision-language model (VLM) provide visible damage evidence from equipment photos, and a retrieval-augmented chatbot answers maintenance questions with cited sources from maintenance manuals.

🔗 **Live Deployed App:** `[Paste your Streamlit Community Cloud URL here]`

---

## Key Features

- **Overview:** Number of machines, readings analysed and alerts raised for 6 pumps and compressors at Kerteh, Pengerang, Bintulu, Labuan and Miri.
- **Anomaly Monitoring:** Sensor trends (vibration, temperature, pressure, motor current) for each machine, with Isolation Forest alerts and known fault periods marked.
- **Alert Explanation:** Z-score of each sensor against the normal running baseline, showing which sensor deviates most for a selected alert.
- **Image Evidence:**
  1. **YOLOv8** locates visible corrosion with bounding boxes and confidence scores.
  2. **LLaVA (VLM)** describes the visible condition and severity in words.
  3. The image finding is shown next to the machine's latest sensor alert.
- **Document Search:** BM25 keyword search over pump and compressed air maintenance manuals.
- **Maintenance Chatbot:** Retrieval-augmented answers from the maintenance manuals using a local LLM (Ollama), with the source page shown for each answer.

> The chatbot and VLM description run through Ollama on a local computer. On Streamlit Cloud these two parts show a warning, and all other pages work normally.

---

## Interface Preview

> *Create a `screenshots/` folder in this repository and upload your interface screenshots using the filenames below.*

| Anomaly Monitoring | Image Evidence |
| :---: | :---: |
| ![Anomaly Monitoring](screenshots/anomaly_monitoring.png) | ![Image Evidence](screenshots/image_evidence.png) |

---

## Repository Structure

```text
dsp-1/
├── app.py                        # Streamlit prototype (6 pages)
├── eda.py                        # Exploratory data analysis (figures and tables)
├── requirements.txt              # Python package dependencies
├── packages.txt                  # System packages for OpenCV on Streamlit Cloud
├── dataset/
│   ├── sensor_features.csv       # Synthetic sensor data with 12 engineered features
│   ├── fault_events.csv          # 24 simulated fault events
│   ├── knowledge_chunks.csv      # Text passages from maintenance manuals
│   └── images/                   # Sample equipment photos for the Image Evidence page
├── models/
│   └── best.pt                   # Trained YOLOv8 corrosion detector
├── scripts/
│   └── train_yolo_colab.py       # YOLOv8 training pipeline (Google Colab, T4 GPU)
├── results/
│   ├── yolo_metrics.json         # YOLOv8 validation metrics
│   └── plots/                    # Confusion matrix, PR and F1 curves
└── reports/                      # Created by eda.py (figures and CSV tables)
```

---

## Local Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/[your-username]/dsp-1.git
cd dsp-1
```

### 2. Create & Activate a Virtual Environment
- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install Local Models *(Optional, for the chatbot and VLM)*
Install [Ollama](https://ollama.com), then run:
```bash
ollama pull llama3.2:3b
ollama pull llava
```

### 5. Run the EDA
```bash
python eda.py
```
Figures are saved to `reports/figures/` and tables to `reports/`.

### 6. Launch the Web App
```bash
streamlit run app.py
```
Access the interface in your browser at `http://localhost:8501`.

### 7. Train the YOLOv8 Model *(Google Colab)*
1. Download the corrosion dataset from Roboflow in **YOLOv8** format.
2. Upload it to Google Drive as `My Drive/DSP 1/dataset/corrosion_yolov8.zip`.
3. In Colab, select **Runtime → Change runtime type → T4 GPU**.
4. Paste `scripts/train_yolo_colab.py` into one cell and run it.
5. Copy `best.pt` to `models/` and `yolo_metrics.json` and `plots/` to `results/`.

---

## Model Performance Summary

### Isolation Forest (sensor anomaly detection)

| Equipment | Precision | Recall | F1-score | PR-AUC |
| :--- | :--- | :--- | :--- | :--- |
| **Compressor** | `0.892` | `0.753` | `0.816` | `0.864` |
| **Pump** | `0.904` | `0.661` | `0.764` | `0.826` |

*(Preliminary results. Update with your values from `reports/isolation_forest_results.csv`.)*

### YOLOv8 (corrosion detection)

*(Update with values from `results/yolo_metrics.json`)*

| Metric | Value |
| :--- | :--- |
| **mAP@0.50** | `[0.XX]` |
| **mAP@0.50:0.95** | `[0.XX]` |
| **Precision** | `[0.XX]` |
| **Recall** | `[0.XX]` |

---

## Data Sources

| Data | Use | Source |
| :--- | :--- | :--- |
| SKAB | Calibrating pump sensor behaviour | https://github.com/waico/SKAB |
| MetroPT-3 | Calibrating compressor sensor behaviour | https://archive.ics.uci.edu/dataset/791/metropt+3+dataset |
| MET Malaysia (data.gov.my) | Ambient temperature by site | https://archive.data.gov.my/data/dataset/mean-temperature-rainfall-and-mean-relative-humidity-malaysia |
| Roboflow Corrosion (CC BY 4.0) | Training YOLOv8 | https://universe.roboflow.com/conversionannotations/corrosion-bhyat |
| US DOE Pumping Systems Sourcebook | Maintenance knowledge base | https://www.energy.gov/sites/prod/files/2014/05/f16/pump.pdf |

The sensor dataset in `dataset/` is **synthetic**, generated from statistics of the public datasets above. Original datasets are not redistributed in this repository.

---

## Project Information

**Project:** Data Science Project I (DSP I), Final Year Project
**Student:** Wong Jia Ying (SD24048)
**Supervisor:** Dr. Ku
**Institution:** Universiti Malaysia Pahang Al-Sultan Abdullah (UMPSA)

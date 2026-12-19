# PetroSense-VRAG
 
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
 
A maintenance assistant for pumps and compressors in the Malaysian oil and gas industry. It detects abnormal sensor readings, finds visible damage in equipment photos, and searches maintenance manuals for guidance.
 
🔗 **Live app:** `[Paste your Streamlit link here]`
 
## Features
 
- **Anomaly Monitoring:** Isolation Forest flags abnormal sensor readings.
- **Alert Explanation:** shows which sensor caused each alert and its likely cause.
- **Image Evidence:** YOLOv8 detects corrosion and deformation in equipment photos.
- **Document Search and Chatbot:** finds relevant guidance in maintenance manuals, with page references.
 
## Try the Image Detection
 
Download a photo from the [`images/`](images) folder (click the photo, then **Download raw file**) and upload it on the **Image Evidence** page.
 
| Files | Shows |
| :--- | :--- |
| `Damage_1` – `Damage_4` | Corroded or damaged pipelines |
| `Deform_1`, `Deform_2` | Deformed pipelines |
| `null_1` – `null_3` | Pipelines in normal condition |
 
## Run Locally
 
```bash
pip install -r requirements.txt
streamlit run "Petrosense Prototype.py"
```
 
## Data
 
- **Sensor data:** synthetic, based on SKAB, MetroPT-3 and MET Malaysia weather data.
- **Images:** [Gas Pipelines Deformation dataset](https://universe.roboflow.com/qqq-lxsxh/gas-pipelines-deformation-kqehw) (Roboflow, CC0).
- **Manuals:** US DOE Pumping and Compressed Air Sourcebooks, Suruhanjaya Tenaga guidelines.
 
## Project
 
Data Science Project I (DSP I) by Wong Jia Ying (SD24048), supervised by Dr. Ku, UMPSA.
 
> Outputs are for decision support only. Final maintenance decisions remain with qualified personnel.

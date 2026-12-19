## Synthetic Dataset

The synthetic dataset generated for this project is available on Google Drive:

| File | Description | Link |
|---|---|---|
| sensor_readings.csv | Raw synthetic sensor data (6 machines, 30 days, 10-minute intervals) | [Download](https://drive.google.com/file/d/1yMWbHQ7XO57zBgYFeWPmne8Dpdc3Q9PL/view?usp=sharing) |
| sensor_features.csv | Cleaned data with 12 engineered time-series features | [Download](https://drive.google.com/file/d/1QMyF7ppJ4-UyjgURDyyCsX0jg9-dcbK9/view?usp=sharing) |
| fault_events.csv | List of the 24 simulated fault events | [Download](https://drive.google.com/file/d/16vd5nTaM9s16o5IXlk-wcvWd4aJDvMNB/view?usp=sharing) |
| calibration.json | Parameters derived from SKAB, MetroPT-3 and MET Malaysia data | [Download](https://drive.google.com/file/d/1GU5nFdQ83FlMf1ePkCnFGDoWMQ0sSxkt/view?usp=sharing) |

To use them, download the files into `petrosense/data/processed/` and run `eda.py`, `anomaly_detection.py` or `streamlit run app.py`.

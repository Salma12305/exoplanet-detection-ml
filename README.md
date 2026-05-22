# Exoplanet Detection Using Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![NASA](https://img.shields.io/badge/NASA-0B3D91?style=for-the-badge&logo=nasa&logoColor=white)
![Kepler](https://img.shields.io/badge/Kepler-KOI%20Data-darkblue?style=for-the-badge)
![TESS](https://img.shields.io/badge/TESS-TOI%20Data-purple?style=for-the-badge)
![Space Apps](https://img.shields.io/badge/NASA%20Space%20Apps-Challenge-red?style=for-the-badge)

A machine learning project developed for the **NASA Space Apps Challenge** that detects and classifies exoplanet candidates from Kepler (KOI) and TESS (TOI) transit photometry data.

---

## Overview

Exoplanet detection traditionally relies on expert manual review of light curves. This project automates the classification of planetary candidates using supervised machine learning pipelines trained on confirmed and false-positive labeled data from NASA's Exoplanet Archive.

---

## Datasets

| File | Source | Description |
|---|---|---|
| `cumulative_2025.10.02_21.41.35.csv` | NASA Exoplanet Archive | Kepler cumulative KOI table |
| `k2pandc_2025.10.02_21.42.54.csv` | NASA Exoplanet Archive | K2 planet candidates |
| `TOI_2025.10.02_21.42.24.csv` | NASA Exoplanet Archive | TESS Objects of Interest |
| `test_single_koi.csv` | Custom | Single-entry test case |

---

## ML Pipelines

Two trained scikit-learn pipelines are provided as serialized `.joblib` files:

| Pipeline | Data Source | Target |
|---|---|---|
| `koi_pipeline.joblib` | Kepler KOI data | Classify: CANDIDATE / FALSE POSITIVE / CONFIRMED |
| `tess_pipeline.joblib` | TESS TOI data | Classify: planetary candidates |

---

## Features Used

The models are trained on transit signal parameters including:
- **Orbital period** — time between transits
- **Transit depth** — fractional flux decrease
- **Transit duration** — length of the transit event
- **Stellar parameters** — effective temperature, surface gravity, stellar radius
- **Signal-to-noise ratio** of the transit detection

---

## How to Use

```python
import joblib
import pandas as pd

# Load the pipeline
pipeline = joblib.load('New folder/koi_pipeline.joblib')

# Predict on new data
df = pd.read_csv('test_single_koi.csv')
predictions = pipeline.predict(df)
print(predictions)
```

---

## Demo

A screen recording of the project demo is included as `Screencast from 2025-10-03 20-45-15.webm`.

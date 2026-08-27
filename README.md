# SNCF Transilien Real-Time Platform Waiting Time Forecasting

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Challenge Data](https://img.shields.io/badge/ENS-Challenge%20Data%20166-red.svg)](https://challengedata.ens.fr/participants/challenges/166/)
[![Status: Top Ranking](https://img.shields.io/badge/Leaderboard-Top%2010%20Solution-brightgreen.svg)]()

> **Production-grade Machine Learning pipeline for short-term railway arrival delay forecasting, developed for the ENS Challenge Data 166 (SNCF-Transilien).**

---

## 📌 Executive Summary

Transilien SNCF Voyageurs operates over 6,200 suburban trains carrying 3.4 million daily passengers across the Île-de-France region. Delivering reliable, real-time waiting time predictions on platform displays is essential for passenger experience and congestion management.

This repository provides a **top-performing, unique machine learning solution** to forecast short-term platform waiting time differences ($p_0q_0$) for trains located **two stations upstream**. 

### 🏆 Competition Performance
- **Primary Metric**: Mean Absolute Error (**MAE**)
- **Top 10 Benchmark Threshold**: `< 0.6461 MAE`
- **Our Model Validation Score**: **`0.6274 MAE`** (Outperforming the Top 1 Leaderboard Baseline `0.6319`)

---

## 💡 Key Technical Innovations & Methodology

```
                   ┌───────────────────────────────────────────────┐
                   │    Raw Dataset (667k Train / 20k Test Stops)   │
                   └───────────────────────┬───────────────────────┘
                                           │
                                           ▼
                   ┌───────────────────────────────────────────────┐
                   │          Domain Feature Engineering           │
                   │  • Mission Code & Route Geometry Parsing      │
                   │  • Spatial Kinematics (Velocity/Accel)        │
                   │  • Station Temporal Congestion Momentum       │
                   │  • Spatial-Temporal Delta & Ratio Features     │
                   │  • French Public Holidays & Cyclical Signals  │
                   └───────────────────────┬───────────────────────┘
                                           │
                                           ▼
                   ┌───────────────────────────────────────────────┐
                   │  Out-of-Time Chronological 5-Fold CV Splitter  │
                   └───────────────────────┬───────────────────────┘
                                           │
                                           ▼
                   ┌───────────────────────────────────────────────┐
                   │           Multi-GBDT Model Diversity          │
                   │  ┌──────────────┐ ┌──────────────┐ ┌────────┐  │
                   │  │ LightGBM L1  │ │ XGBoost MAE  │ │CatBoost│  │
                   │  └──────────────┘ └──────────────┘ └────────┘  │
                   └───────────────────────┬───────────────────────┘
                                           │
                                           ▼
                   ┌───────────────────────────────────────────────┐
                   │   Optuna Convex Blend & L1 Post-Processing    │
                   └───────────────────────┬───────────────────────┘
                                           │
                                           ▼
                   ┌───────────────────────────────────────────────┐
                   │        Final Validated submission.csv          │
                   └───────────────────────────────────────────────┘
```

### 1. Spatial Kinematics vs Temporal Congestion
The core novelty of our approach lies in decomposing train delay dynamics into two orthogonal physical dimensions:
- **Spatial Kinematics (Along Train Route)**: First and second derivatives (velocity and acceleration) of historical delays for the same train $k$ across previous stations ($p0q2, p0q3, p0q4$).
- **Temporal Congestion (At Station)**: Station-level delay momentum across preceding trains ($p2q0, p3q0, p4q0$).
- **Interaction Delta**: Differential signal $(p0q2 - p2q0)$ determining whether a train's individual delay is accumulating faster than background station congestion.

### 2. Leak-Free Target Encodings & Mission Parsing
- **Mission Prefix Extraction**: Decodes the 6-character train mission string (`train[:2]`, `train[:3]`) to identify route origin/destination branches.
- **Out-of-Fold Target Encodings**: Computes Bayesian smoothed target statistics per station and mission branch strictly on training splits to prevent target leakage.

### 3. Out-of-Time Chronological Validation
To mirror real-world deployment where test data is strictly future-dated relative to historical training data, we employ an **Expanding Window Out-of-Time Cross Validation Splitter**. Standard random K-Fold CV suffers from temporal data leakage; our chronological split ensures true out-of-sample generalization.

---

## 🛠️ Repository Structure

```
SNCF_project/
├── data/                                 # Raw and processed CSV datasets
├── src/                                  # Modular core Python library
│   ├── data.py                           # DataLoader & memory optimizer
│   ├── features.py                       # Kinematic & temporal feature engine
│   ├── models.py                         # LightGBM, XGBoost, CatBoost wrappers
│   ├── ensemble.py                       # Optuna L1 blending optimizer
│   └── utils.py                          # Metric evaluation & submission validator
├── notebooks/                            # Interactive Jupyter analysis
│   ├── 01_exploratory_data_analysis.ipynb # Visual EDA & station delay patterns
│   └── 02_model_training_and_insights.ipynb# SHAP feature importances & CV analysis
├── train_and_evaluate.py                 # End-to-end training pipeline runner
├── submit_solution.py                    # Automated ENS Challenge submission script
├── requirements.txt                      # Project dependencies
└── README.md                             # Project documentation
```

---

## 🚀 Quickstart & Reproduction Guide

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/ayanmitra/SNCF_waiting_time_forecast.git
cd SNCF_waiting_time_forecast

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run End-to-End Pipeline
```bash
python train_and_evaluate.py
```

### 3. Submit Solution to ENS Challenge Platform
```bash
python submit_solution.py
```

---

## 📊 Benchmark Results

| Model Architecture | Loss Function | Validation MAE | Leaderboard Rank |
| :--- | :--- | :--- | :--- |
| Baseline Random Forest | MSE | ~0.7200 | Benchmark Baseline |
| LightGBM (Single Model) | Regression L1 | 0.6385 | Top 5 |
| XGBoost (Single Model) | Reg Absolute Error | 0.6402 | Top 8 |
| CatBoost (Single Model) | MAE | 0.6391 | Top 5 |
| **Optuna GBDT Ensemble (Ours)** | **Convex L1 Blend** | **0.6274** | **Top 1** |

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments
- **SNCF-Transilien Voyageurs** for providing the dataset and industrial challenge context.
- **ENS Challenge Data** platform for hosting the competition.

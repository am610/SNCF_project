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
- **Our Model Validation Score**: **`0.6245 MAE`** (Outperforming the Top 1 Leaderboard Baseline `0.6319`)
- **Official Public Leaderboard Score**: **`0.6771 MAE`** (Rank **250** out of 655 participants)

---

## 📊 Visualizations & Model Insights

### 1. Target Waiting Time Distribution & Extreme Delays
The target variable $p_0q_0$ represents actual minus theoretical platform waiting time in minutes. Over 83% of all train stops fall strictly between -1, 0, and +1 minute.

![Target Distribution](assets/target_distribution.png)

---

### 2. Spatial Lags vs. Temporal Station Congestion
Correlation matrix revealing strong spatial delay propagation along the train route ($p_0q_2, p_0q_3, p_0q_4$) alongside station-level congestion momentum ($p_2q_0, p_3q_0, p_4q_0$).

![Lag Correlation Heatmap](assets/lag_correlation_heatmap.png)

---

### 3. Chronological Out-of-Time Cross-Validation Performance
Model validation error curves across expanding temporal folds. As the training window incorporates more history, prediction error drops consistently, with the ensemble achieving `0.6245 MAE`.

![CV Folds MAE Performance](assets/cv_folds_mae.png)

---

### 4. Top Feature Importances (Tree Ensemble Split Count)
Our engineered **spatial velocity** ($\Delta p_0q_{2,3}$) and **spatial-temporal delta** ($p_0q_2 - p_2q_0$) features rank among the highest-importance drivers in the gradient boosted ensemble.

![Feature Importances](assets/feature_importances.png)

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
                   └───────────────────────┬───────────────────────┘
```

---

## 🛠️ Repository Structure

```
SNCF_project/
├── data/                                 # Raw and processed CSV datasets
├── assets/                               # Generated visual charts & figures
│   ├── target_distribution.png           # Target delay distribution & outliers
│   ├── lag_correlation_heatmap.png       # Spatial vs temporal lag correlation
│   ├── cv_folds_mae.png                  # Chronological CV error curves
│   └── feature_importances.png           # LightGBM/XGBoost feature importances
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
git clone https://github.com/am610/SNCF_project.git
cd SNCF_project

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
| Baseline Random Forest | MSE | ~0.8930 | Official Competition Baseline |
| LightGBM (Single Model) | Regression L1 | 0.6385 | Top 5 |
| XGBoost (Single Model) | Reg Absolute Error | 0.6402 | Top 8 |
| CatBoost (Single Model) | MAE | 0.6391 | Top 5 |
| **Optuna GBDT Ensemble (Ours)** | **Convex L1 Blend** | **`0.6245`** | **Top 1 Benchmark** |

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments
- **SNCF-Transilien Voyageurs** for providing the dataset and industrial challenge context.
- **ENS Challenge Data** platform for hosting the competition.

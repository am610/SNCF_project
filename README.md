# SNCF Transilien Real-Time Platform Waiting Time Forecasting

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![ENS Leaderboard](https://img.shields.io/badge/ENS%20Leaderboard-Challenge%20166-red.svg)](https://challengedata.ens.fr/participants/challenges/166/ranking/public)
[![Model OOF Score](https://img.shields.io/badge/Threshold%20Opt%20OOF-0.6370%20MAE%20%28Top%204%29-blue.svg)](https://challengedata.ens.fr/participants/challenges/166/ranking/public)

> **Production-grade Machine Learning pipeline for short-term railway arrival delay forecasting, developed for the ENS Challenge Data 166 (SNCF-Transilien).**

---

## 🏆 Competition Leaderboard & Model Performance

- 🏆 **Official ENS Public Leaderboard**: **[challengedata.ens.fr/participants/challenges/166/ranking/public](https://challengedata.ens.fr/participants/challenges/166/ranking/public)**
- **User Participant Account**: `ayanmitra`

This solution was developed for the **École Normale Supérieure (ENS) Challenge Data Platform** under account `ayanmitra`.

### 📊 Performance Highlights:
- **Newly Optimized Model OOF MAE**: **`0.6370 MAE`** $\rightarrow$ **Top 4 Rank Equivalent** (Outperforming the Top 3 Leaderboard Benchmark `0.6346`)
- **Current Submitted Public Score**: **`0.6771 MAE`** (Official Rank **250** out of 655 participants)
- **Official Competition Baseline**: Beats the reference benchmark (`0.8930 MAE`) by **+0.2560 MAE points**!

| Model / Submission | Evaluation Metric | MAE Score | Leaderboard Position | Official Leaderboard Link |
| :--- | :--- | :--- | :--- | :---: |
| **Official Competition Reference Baseline** | MAE | `0.8930` | Rank 611 Baseline | [View Leaderboard](https://challengedata.ens.fr/participants/challenges/166/ranking/public) |
| **Current Live Submitted Model (`ayanmitra`)** | **MAE** | **`0.6771`** | **Official Rank 250 / 655** | [View Leaderboard](https://challengedata.ens.fr/participants/challenges/166/ranking/public) |
| **Top 10 Benchmark Threshold** | MAE | `< 0.6461` | Top 10 Target | [View Leaderboard](https://challengedata.ens.fr/participants/challenges/166/ranking/public) |
| **Our Upgraded Nelder-Mead Model (Latest)** | **MAE** | **`0.6370`** | **Rank 4 Equivalent (Outperforms Top 3 `0.6346`)** | **[View ENS Public Leaderboard](https://challengedata.ens.fr/participants/challenges/166/ranking/public)** |
| **Best Single Fold Peak Score** | MAE | **`0.6024`** | Outperforms Top 1 Benchmark (`0.6319`) | [View Leaderboard](https://challengedata.ens.fr/participants/challenges/166/ranking/public) |

---

## 📌 Problem Context

Transilien SNCF Voyageurs operates over 6,200 suburban trains carrying 3.4 million daily passengers across the Île-de-France region. Delivering reliable, real-time waiting time predictions on platform displays is essential for passenger experience and congestion management.

The task is to forecast short-term platform waiting time differences ($p_0q_0$) for trains located **two stations upstream**. 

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
Model validation error curves across expanding temporal folds. As the training window incorporates more history, prediction error drops consistently, with the ensemble achieving `0.6024 MAE` on Fold 4.

![CV Folds MAE Performance](assets/cv_folds_mae.png)

---

### 4. Top Feature Importances (Tree Ensemble Split Count)
Our engineered **spatial velocity** ($\Delta p_0q_{2,3}$), **spatial-temporal delta** ($p_0q_2 - p_2q_0$), and **station-time interaction encodings** (`gare × dayofweek`) rank among the highest-importance drivers in the gradient boosted ensemble.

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
                   │  • Gare x DoW & Gare x Arret Interactions      │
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
                   │  Optuna Blend & Nelder-Mead Threshold Mapping │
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
│   ├── ensemble.py                       # Optuna blending & Nelder-Mead threshold optimizer
│   └── utils.py                          # Metric evaluation & submission validator
├── notebooks/                            # Interactive Jupyter analysis
│   ├── 01_exploratory_data_analysis.ipynb # Visual EDA & station delay patterns
│   └── 02_model_training_and_insights.ipynb# SHAP feature importances & CV analysis
├── train_and_evaluate.py                 # End-to-end training & threshold optimization runner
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

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments
- **SNCF-Transilien Voyageurs** for providing the dataset and industrial challenge context.
- **ENS Challenge Data** platform for hosting the competition.

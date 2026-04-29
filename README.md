# 🌊 Jakarta Flood Early Warning System

A machine learning project to predict flood risk in Jakarta using historical water level data from flood monitoring stations.

---

## 📌 Overview

Flooding is one of the most frequent urban risks in Jakarta.
This project builds an **early warning system** that predicts potential flood risk for the next day (H+1) using historical water level patterns.

The system is designed with a **real-world machine learning pipeline**, including:

* data preprocessing
* feature engineering
* leakage handling
* time-based validation
* interactive dashboard (Streamlit)

---

## 🎯 Problem Statement

Predict whether a **flood-risk condition** will occur on the next day (H+1) based on historical water level data.

Target:

```
0 → Safe  
1 → Flood Risk
```

---

## 📊 Dataset

The dataset is based on Jakarta flood monitoring stations (pintu air).

Key features:

* `lag1` → water level (H-1)
* `lag2` → water level (H-2)
* `lag3` → water level (H-3)
* `mean_3` → rolling average (3 periods)
* `day`, `month`, `dayofweek`
* `pintu_air_code`

---

## ⚙️ Machine Learning Approach

Model:

```
Random Forest Classifier
```

Validation:

```
Time-based split (NOT random split)
```

This prevents **data leakage** and ensures realistic prediction performance.

---

## 📈 Model Performance

```
Accuracy: ~95%

Flood Risk (Class 1):
Precision: 0.74  
Recall: 0.93  
F1-score: 0.83
```

💡 Insight:

> The model prioritizes **high recall** to minimize missed flood events, which is critical in early warning systems.

---

## 🌐 Dashboard

The Streamlit dashboard provides:

* flood risk probability
* real-time prediction (H+1)
* gate-based filtering (pintu air)
* historical water level trend
* flood distribution visualization
* feature importance

Run locally:

```bash
python -m streamlit run app/dashboard.py
```

---

## 🧠 Key Learning Points

This project demonstrates:

* handling **real Indonesian public data**
* building **time-series ML features**
* identifying and fixing **data leakage**
* applying **time-based validation**
* developing an **interactive dashboard**

---

## 💼 Business Impact

This system can support **early flood monitoring in Jakarta** by providing predictive insights one day in advance.

High recall ensures:

* fewer missed flood events
* better preparedness
* improved decision-making for mitigation

---

## 🛠️ Tech Stack

* Python
* Pandas
* Scikit-learn
* Random Forest
* Plotly
* Streamlit
* Joblib

---

## 📁 Project Structure

```
jakarta-flood-warning/
│
├── app/
│   └── dashboard.py
│
├── data/
├── models/
├── reports/
├── src/
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 🚀 How to Run

### 1. Setup environment

```bash
conda create -n flood python=3.10 -y
conda activate flood
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run pipeline

```bash
python src/download_water_level.py
python src/clean_water_level.py
python src/build_dataset.py
python src/train_model.py
python src/make_visualizations.py
```

### 4. Run dashboard

```bash
python -m streamlit run app/dashboard.py
```

---

## 👤 Author

Agung

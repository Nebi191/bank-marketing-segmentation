# 🏦 Bank Marketing Customer Segmentation

[![GitHub](https://img.shields.io/badge/GitHub-repo-blue)](https://github.com/Nebi191/bank-marketing-segmentation)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![sklearn](https://img.shields.io/badge/sklearn-1.6.1-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-green)

Unsupervised clustering + supervised extension...

Unsupervised clustering + supervised extension pipeline on the UCI Bank Marketing dataset.  
**Key finding:** Cluster 1 achieves **64% term deposit conversion rate** vs. 11% dataset average.

---

## 📌 Project Overview

A Portuguese bank ran a telemarketing campaign (2008–2010) to sell term deposits. This project segments customers into behaviorally and economically distinct groups, then validates those segments using a LightGBM classifier.

**Business question:** Which customer profiles are most likely to subscribe to a term deposit — and can segment labels improve predictive performance?

---

## 📁 Project Structure

```
bank-marketing-clustering/
│
├── 01_EDA.ipynb                  # Exploratory data analysis
├── 02_Preprocessing.ipynb        # Feature engineering + pipeline
├── 03_Clustering.ipynb           # KMeans, Elbow, Silhouette, profiling
├── 04_Supervised_Extension.ipynb # LightGBM + SHAP
│
├── preprocessing_pipeline.pkl    # Fitted ColumnTransformer pipeline
├── lgbm_baseline.pkl             # Best baseline LightGBM model
├── lgbm_cluster.pkl              # Best cluster-augmented LightGBM model
│
├── X_scaled.npy                  # Preprocessed feature matrix (41188 × 48)
├── y_target.npy                  # Binary target array
├── df_processed.csv              # Cleaned DataFrame pre-clustering
├── df_clustered.csv              # DataFrame with cluster labels
│
└── README.md
```

---

## 🗂️ Dataset

- **Source:** [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing) — Moro et al., 2014
- **Size:** 41,188 rows × 20 features + 1 target
- **Target:** `y` — did the client subscribe a term deposit? (binary: yes/no)
- **Class imbalance:** 89% no / 11% yes

**Three feature groups:**

| Group | Features | Description |
|-------|----------|-------------|
| Demographic | age, job, education, marital... | Who is the client? |
| Campaign behaviour | campaign, pdays, previous, poutcome... | What happened during outreach? |
| Macroeconomic | euribor3m, emp.var.rate, nr.employed... | What was the economic context? |

---

## ⚙️ Methodology

### 1. EDA
- Identified `duration` as a data leakage feature → dropped
- Detected `pdays=999` (96.3% of rows) as a special "never contacted" code
- Found high multicollinearity among macro features (euribor3m ↔ nr.employed: r=0.95)
- Key insight: conversion rate is ~5× higher when euribor3m is low (economic downturn)

### 2. Preprocessing
- `pdays` → binary flag `was_contacted_before`
- `campaign` → log-transformed (`campaign_log`)
- New interaction features: `econ_pressure = nr.employed × euribor3m`, `contact_depth = was_contacted_before × previous`
- `education` → OrdinalEncoder (illiterate → university.degree)
- Remaining categoricals → OneHotEncoder (drop_first=True)
- Numerics → StandardScaler
- Full sklearn `ColumnTransformer` + `Pipeline` → saved as `.pkl`

### 3. Clustering
- Algorithm: KMeans
- k selection: Elbow method + Silhouette score → **k=4**
- Silhouette score at k=4: 0.2088

### 4. Supervised Extension
- Two LightGBM models compared: baseline vs. cluster-augmented
- Hyperparameter tuning: RandomizedSearchCV (60 iterations, StratifiedKFold cv=3)
- Metric: PR-AUC (appropriate for imbalanced classification)
- SHAP values for interpretability

---

## 📊 Results

### Cluster Profiles

| Cluster | Size | Conversion | euribor3m | emp.var.rate | previous | Profile |
|---------|------|-----------|-----------|--------------|----------|---------|
| 0 | 14,893 | 5% | 4.83 | +1.13 | 0.02 | Economic comfort — cold segment |
| **1** | **1,517** | **64%** 🏆 | **0.98** | **-2.09** | **1.69** | **Crisis-era loyal contacts** |
| 2 | 12,757 | 5% | 4.81 | +1.10 | 0.03 | Economic comfort — cold segment |
| 3 | 12,021 | 19% | 1.21 | -2.02 | 0.32 | Crisis-era general audience |

**Cluster 1 — "Crisis-Era Loyal Contacts":**  
Contacted during economic downturn (low euribor, negative employment growth), previously reached multiple times. Seeking safe, guaranteed returns when the broader economy is contracting. Conversion rate is **5.8× the dataset average**.

### LightGBM Performance

| Model | Train PR-AUC | Test PR-AUC | Overfit Gap |
|-------|-------------|------------|-------------|
| Baseline | 0.5139 | **0.4937** | 0.0202 ✅ |
| Cluster-augmented | 0.5498 | 0.4885 | 0.0614 ⚠️ |

- Baseline with `reg_alpha=1.0` (L1) achieved the best generalisation
- Cluster feature provided minimal PR-AUC uplift but reduced overfitting in earlier experiments
- `reg_alpha=1.0` was the primary driver of improvement over the initial baseline (+0.0067)

### SHAP — Top Features (Baseline Model)

| Rank | Feature | Direction |
|------|---------|-----------|
| 1 | nr.employed | High → negative |
| 2 | euribor3m | High → negative |
| 3 | contact_telephone | Telephone → negative |
| 4 | campaign_log | High → negative |
| 5 | cons.price.idx | — |
| 10 | econ_pressure | Moderate positive signal |

Macroeconomic context dominates model decisions — consistent with clustering findings.

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn lightgbm shap matplotlib seaborn joblib

# 2. Place dataset in project root
# bank-additional-full.csv

# 3. Run notebooks in order
jupyter notebook 01_EDA.ipynb
jupyter notebook 02_Preprocessing.ipynb
jupyter notebook 03_Clustering.ipynb
jupyter notebook 04_Supervised_Extension.ipynb
```

---

## 🔑 Key Takeaways

- **Macroeconomic timing matters more than demographics** — euribor3m and nr.employed are the strongest predictors of subscription
- **A small, high-value segment exists** — 1,517 clients (~3.7%) with 64% conversion, identifiable before the call
- **Feature engineering insight** — interaction features added moderate signal; regularisation (L1) was the more impactful intervention
- **Clustering as validation** — cluster labels reduced model overfitting even when PR-AUC uplift was marginal, suggesting segments capture genuine structure

---

## 📚 Reference

S. Moro, P. Cortez and P. Rita. *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems, 2014. doi:10.1016/j.dss.2014.03.001


# Term Deposit Prediction — Mid-Term ML Project

## Problem Description

Predict whether a bank client will subscribe to a term deposit based on phone marketing campaign data from a Portuguese bank.

- **41,188 records**, 21 features (client demographics, campaign details, macroeconomic indicators)
- Target `y` is heavily imbalanced: ~11% positive vs ~89% negative
- `duration` excluded from modeling — only known after the call ends (data leakage)

## Project Structure

```
├── notebooks/
│   ├── Mid_term_Project.ipynb        # Assignment description
│   ├── Part1_EDA.ipynb               # EDA, hypotheses, metric selection
│   └── Part2_Modeling.ipynb          # Preprocessing, modeling, SHAP, error analysis
├── src/helpers/                      # Reusable code (EDA, preprocessing, modeling, persistence)
├── data/raw/                         # Original dataset
├── data/processed/                   # Preprocessed dataset
├── saved_models/                     # All trained models with metadata
└── pyproject.toml
```

## What Was Done

**EDA**: univariate/bivariate analysis of all features, correlation heatmap, outlier detection, class imbalance analysis. Chose ROC-AUC + F1 as evaluation metrics (accuracy misleading at ~89% majority class).

**Preprocessing**: dropped `duration`, capped `campaign` outliers at 99th percentile, created `previously_contacted` flag from `pdays`, grouped education levels, one-hot + binary encoding, StandardScaler. Train/test split 80/20 stratified.

**Modeling**: trained Logistic Regression, kNN, Decision Tree, XGBoost, LightGBM. Handled imbalance via class weights / `scale_pos_weight` / SMOTE. Tuned XGBoost with RandomizedSearchCV and Hyperopt. Optimized decision threshold. Ran SHAP analysis and error analysis.

## Model Results

| Model | Val AUROC | Val F1 | Comment |
|---|---|---|---|
| Logistic Regression | 0.8012 | 0.469 | Solid baseline, no overfitting |
| kNN (k=29) | 0.7647 | 0.350 | Severe overfitting |
| Decision Tree (depth=6) | 0.7932 | 0.447 | Good generalization |
| XGBoost (baseline) | 0.8140 | 0.481 | Best baseline |
| LightGBM (baseline) | 0.8142 | 0.480 | Nearly identical to XGBoost |
| XGBoost + SMOTE | 0.8066 | 0.499 | SMOTE boosts F1, drops AUROC |
| XGBoost (RandomizedSearch) | 0.8169 | 0.491 | 30 candidates, 5-fold CV |
| XGBoost (Hyperopt) | 0.8185 | 0.491 | 100 evals, 5-fold CV |
| **XGBoost (Hyperopt) + threshold** | **0.8185** | **0.529** | **Best model, threshold=0.612** |

## Key Findings

- **Macroeconomic features dominate** (`nr.employed`, `emp.var.rate`, `euribor3m`) — lower values push toward subscription
- **`poutcome_success`** and **`previously_contacted`** are strong positive signals; `contact_cellular` outperforms telephone
- Most errors (FN) are first-time contacts during high-volume months (May, Jul, Aug)

## What Could Be Improved

- Model struggles with first-time contacts (no prior campaign history) -> some proxy features could help
- Heavy macro-feature dependence may limit generalization across economic periods
- Multicollinearity among macro features (0.91-0.97) could be addressed with PCA
- Only XGBoost was tuned; LightGBM tuning or stacking could yield further gains
- kNN suffered from high dimensionality -> feature selection could help

## How to Run

```bash
uv sync --group machine-learning --group visualization

# Run notebooks in order:
# 1. notebooks/Part1_EDA.ipynb
# 2. notebooks/Part2_Modeling.ipynb
```

A `.env` file with a Kaggle API key is required to download the dataset (see `.env.example`).

## Dataset Source

[Kaggle: bankadditionalfullcsv](https://www.kaggle.com/datasets/sahistapatel96/bankadditionalfullcsv) | [UCI ML Repository — Bank Marketing](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing)

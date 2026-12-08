# Titanic Survival Predictor — Model Comparison & Validation Report

## 1. Executive Summary

- **Retained Production Model:** Existing `RandomForestClassifier` (`n_estimators=300`, `max_depth=6`, `min_samples_leaf=3`, 7 original features) in `ml-api/models/titanic_model.joblib`.
- **Top Training-CV Candidate:** `Tuned HistGradientBoosting (+ is_child)` saved separately in `ml-api/models/titanic_model_candidate.joblib` (Nested CV `82.59% ± 2.70%`).
- **Locked Holdout Test Result (179 samples, evaluated once):**
  - **Baseline Random Forest:** Accuracy **81.01%**, Precision `0.8723`, Recall `0.5942`, F1 `0.7069`, Balanced Accuracy `0.7698`, ROC-AUC **0.8337**, Brier Score **0.1436**.
  - **Candidate (`Tuned HistGradientBoosting`) @ 0.50:** Accuracy **79.89%**, Precision `0.7705`, Recall `0.6812`, F1 `0.7231`, Balanced Accuracy `0.7769`, ROC-AUC `0.8094`, Brier Score `0.1617`.
  - **Paired Bootstrap 95% CI (Candidate − Baseline Accuracy):** `[-5.59%, +3.35%]` (Candidate won 7 cases, Baseline won 9 cases).
- **Decision:** Because the training-CV gain did not generalize statistically or practically to the locked holdout test set—and the baseline Random Forest achieved higher holdout accuracy, higher ROC-AUC, and better probability calibration (lower Brier score) with zero custom transformer dependency—we **retain the existing Random Forest in production**.

## 2. Feature Engineering Experiments (5-Fold Stratified CV on Training Set Only)

| Feature Configuration | CV Accuracy | CV Std | CV F1 | CV ROC-AUC |
|---|---:|---:|---:|---:|
| `baseline_7_features` | 81.32% | ±3.26% | 0.7311 | 0.8714 |
| `plus_family_size` | 81.60% | ±2.80% | 0.7339 | 0.8750 |
| `plus_is_alone` | 81.74% | ±3.29% | 0.7332 | 0.8729 |
| `plus_fare_per_person` | 81.88% | ±3.18% | 0.7424 | 0.8786 |
| `plus_age_group` | 82.02% | ±2.17% | 0.7412 | 0.8724 |
| `age_group_replacing_age` | 81.60% | ±2.24% | 0.7307 | 0.8672 |
| `plus_family_cat` | 81.60% | ±1.95% | 0.7383 | 0.8735 |
| `plus_is_child` | 82.44% | ±2.55% | 0.7438 | 0.8733 |
| `combo_family_fare_alone` | 81.32% | ±2.80% | 0.7346 | 0.8777 |
| `combo_all_derived` | 80.62% | ±2.60% | 0.7242 | 0.8808 |

### Extra Dataset Columns Evaluated Separately (Training Set Only)

| Extra Columns | CV Accuracy | CV Std | CV F1 | Notes |
|---|---:|---:|---:|---|
| `who`, `adult_male` | 82.58% | ±2.36% | 0.7502 | Derivable from `sex` + `age < 16` |
| `alone` | 81.04% | ±3.03% | 0.7258 | Redundant with `sibsp + parch == 0` |
| `deck` | 82.02% | ±1.53% | 0.7433 | 77.2% missing (688/891); not collected in UI |

## 3. Full Algorithm & Hyperparameter Comparison (Identical 5-Fold Stratified CV on `X_train`)

| Model | Nested CV Acc | 5-Fold CV Acc | CV Std | Precision | Recall | F1 | Balanced Acc | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier (Most Frequent) | — | 61.66% | ±0.27% | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5000 |
| Existing Random Forest (7 feats) | — | 81.32% | ±3.26% | 0.8183 | 0.6628 | 0.7311 | 0.7848 | 0.8714 |
| Engineered Random Forest (+ is_child) | — | 82.44% | ±2.55% | 0.8444 | 0.6665 | 0.7438 | 0.7946 | 0.8733 |
| Tuned Random Forest | 82.30% ± 0.94% | 81.46% | ±2.75% | 0.7974 | 0.6995 | 0.7440 | 0.7929 | 0.8764 |
| Tuned Extra Trees | 80.34% ± 0.72% | 82.72% | ±2.42% | 0.8807 | 0.6373 | 0.7375 | 0.7914 | 0.8651 |
| Tuned Gradient Boosting | 81.88% ± 0.92% | 82.59% | ±2.88% | 0.8075 | 0.7215 | 0.7612 | 0.8062 | 0.8829 |
| Tuned HistGradientBoosting | 82.59% ± 2.70% | 82.44% | ±2.62% | 0.8108 | 0.7143 | 0.7581 | 0.8037 | 0.8736 |
| Tuned SVC (RBF) | 82.02% ± 1.76% | 82.72% | ±1.15% | 0.8458 | 0.6740 | 0.7492 | 0.7983 | 0.8338 |
| Tuned Logistic Regression | 79.78% ± 2.65% | 81.32% | ±1.61% | 0.7959 | 0.6924 | 0.7393 | 0.7904 | 0.8524 |

## 4. Out-of-Fold Threshold & Probability Calibration (`X_train` Only)

- **Baseline Random Forest OOF Brier Score:** `0.1288`
- **Candidate (`Tuned HistGradientBoosting`) OOF Brier Score:** Raw `0.1317` | Sigmoid `0.1284` | Isotonic `0.1287`
- **OOF Threshold Sweep:** Default `0.50` gave `82.44%` OOF Acc (`F1 = 0.7573`); `0.62` peaked on OOF at `83.01%` (`F1 = 0.7536`), but dropped to `75.42%` on the locked holdout set — confirming that threshold tuning on 712 training rows overfits.

## 5. Holdout Permutation Feature Importance (Retained Random Forest)

| Feature | Mean Accuracy Drop | Std (30 repeats) |
|---|---:|---:|
| `sex` | +0.1916 | ±0.0283 |
| `pclass` | +0.0767 | ±0.0160 |
| `sibsp` | +0.0212 | ±0.0051 |
| `age` | +0.0188 | ±0.0103 |
| `fare` | +0.0143 | ±0.0055 |
| `embarked` | +0.0127 | ±0.0075 |
| `parch` | +0.0093 | ±0.0026 |

## 6. Visualizations

- `reports/confusion_matrix.png`
- `reports/feature_importance.png`
- `reports/roc_curve.png`

"""Reproducible ML benchmarking, validation, and report generation script.

Evaluates the retained production Random Forest baseline (`ml-api/models/titanic_model.joblib`)
against leak-free feature engineering, 8 algorithms, nested CV hyperparameter tuning,
out-of-fold threshold/calibration analysis, and generates explainability plots in `reports/`.

Never modifies or overwrites `ml-api/models/titanic_model.joblib`.

Usage:
    python ml-api/evaluate_experiments.py
    python ml-api/evaluate_experiments.py --csv path/to/titanic.csv
"""

import argparse
import json
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

API_DIR = Path(__file__).resolve().parent
REPO_ROOT = API_DIR.parent
BASELINE_MODEL_PATH = API_DIR / "models" / "titanic_model.joblib"
REPORTS_DIR = REPO_ROOT / "reports"
BASE_FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]


class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free derived features computed strictly from the 7 passenger inputs."""

    def __init__(
        self,
        add_family_size: bool = False,
        add_is_alone: bool = False,
        add_fare_per_person: bool = False,
        add_age_group: bool = False,
        add_family_cat: bool = False,
        add_is_child: bool = False,
    ):
        self.add_family_size = add_family_size
        self.add_is_alone = add_is_alone
        self.add_fare_per_person = add_fare_per_person
        self.add_age_group = add_age_group
        self.add_family_cat = add_family_cat
        self.add_is_child = add_is_child

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        sibsp = pd.to_numeric(df["sibsp"], errors="coerce").fillna(0)
        parch = pd.to_numeric(df["parch"], errors="coerce").fillna(0)
        fare = pd.to_numeric(df["fare"], errors="coerce")
        age = pd.to_numeric(df["age"], errors="coerce")
        family_size = sibsp + parch + 1

        if self.add_family_size:
            df["family_size"] = family_size
        if self.add_is_alone:
            df["is_alone"] = (family_size == 1).astype(int)
        if self.add_fare_per_person:
            df["fare_per_person"] = fare / np.maximum(family_size, 1)
        if self.add_age_group:
            df["age_group"] = np.where(
                age.isna(),
                "missing",
                np.where(age < 16, "child", np.where(age <= 55, "adult", "senior")),
            )
        if self.add_family_cat:
            df["family_cat"] = np.where(
                family_size == 1,
                "alone",
                np.where(family_size <= 4, "small", "large"),
            )
        if self.add_is_child:
            df["is_child"] = np.where(age.isna(), 0, (age < 16).astype(int))
        return df


def build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str], dense: bool = False
) -> ColumnTransformer:
    num_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
        ]
    )
    return ColumnTransformer(
        [("num", num_pipe, numeric_cols), ("cat", cat_pipe, categorical_cols)]
    )


def eval_metrics(y_true, y_pred, y_prob=None) -> dict:
    res = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None:
        res["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
        res["brier_score"] = round(float(brier_score_loss(y_true, y_prob)), 4)
    return res


def cv_eval_full(pipe, X_tr, y_tr, cv) -> dict:
    s = cross_validate(
        pipe,
        X_tr,
        y_tr,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1", "balanced_accuracy", "roc_auc"],
        n_jobs=1,
    )
    return {
        "cv_acc_mean": round(float(s["test_accuracy"].mean()), 4),
        "cv_acc_std": round(float(s["test_accuracy"].std()), 4),
        "cv_prec_mean": round(float(s["test_precision"].mean()), 4),
        "cv_rec_mean": round(float(s["test_recall"].mean()), 4),
        "cv_f1_mean": round(float(s["test_f1"].mean()), 4),
        "cv_bal_acc_mean": round(float(s["test_balanced_accuracy"].mean()), 4),
        "cv_auc_mean": round(float(s["test_roc_auc"].mean()), 4),
    }


def generate_plots(model, X_test, y_test, reports_dir: Path) -> list[dict]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Did Not Survive (0)", "Survived (1)"])
    ax.set_yticklabels(["Did Not Survive (0)", "Survived (1)"])
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("Actual Label", fontweight="bold")
    ax.set_title("Confusion Matrix — Retained Random Forest (n = 179)", fontweight="bold")
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]}", ha="center", va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontsize=15, fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png")
    plt.close(fig)

    # Permutation Importance
    perm = permutation_importance(
        model, X_test, y_test, n_repeats=30, random_state=42, scoring="accuracy"
    )
    perm_summary = sorted(
        [
            {
                "feature": feat,
                "importance_mean": round(float(mean), 4),
                "importance_std": round(float(std), 4),
            }
            for feat, mean, std in zip(
                BASE_FEATURES, perm.importances_mean, perm.importances_std
            )
        ],
        key=lambda x: x["importance_mean"],
        reverse=True,
    )
    fig, ax = plt.subplots(figsize=(6.8, 4.5), dpi=150)
    feats_plot = [x["feature"] for x in perm_summary][::-1]
    means_plot = [x["importance_mean"] for x in perm_summary][::-1]
    stds_plot = [x["importance_std"] for x in perm_summary][::-1]
    ax.barh(feats_plot, means_plot, xerr=stds_plot, color="#1d4ed8", alpha=0.88, capsize=4)
    ax.axvline(0, color="#64748b", linewidth=0.9, linestyle="--")
    ax.set_xlabel("Mean Decrease in Holdout Accuracy (30 permutations)", fontweight="bold")
    ax.set_title("Permutation Feature Importance — Retained Random Forest", fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(reports_dir / "feature_importance.png")
    plt.close(fig)

    # ROC, PR, and Calibration Curves
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)
    ap_score = average_precision_score(y_test, y_prob)
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=8, strategy="uniform")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    axes[0].plot(fpr, tpr, color="#1d4ed8", lw=2.2, label=f"Random Forest (AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="#94a3b8", lw=1.2, linestyle="--", label="Chance")
    axes[0].set_title("ROC Curve (Holdout Set)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(alpha=0.35)

    axes[1].plot(rec_c, prec_c, color="#0f766e", lw=2.2, label=f"Random Forest (AP = {ap_score:.4f})")
    axes[1].set_title("Precision-Recall Curve", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=9)
    axes[1].grid(alpha=0.35)

    axes[2].plot(prob_pred, prob_true, "o-", color="#1d4ed8", lw=2, label="Random Forest")
    axes[2].plot([0, 1], [0, 1], color="#94a3b8", lw=1.2, linestyle="--", label="Perfect Calibration")
    axes[2].set_title("Calibration Curve (Holdout)", fontweight="bold")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Survival Fraction")
    axes[2].legend(loc="upper left", fontsize=9)
    axes[2].grid(alpha=0.35)

    fig.tight_layout()
    fig.savefig(reports_dir / "roc_curve.png")
    plt.close(fig)

    return perm_summary


def main():
    parser = argparse.ArgumentParser(description="Reproduce Titanic ML capstone experiments.")
    parser.add_argument("--csv", type=str, default=None, help="Optional local CSV path for Titanic dataset.")
    args = parser.parse_args()

    df_full = pd.read_csv(args.csv) if args.csv else sns.load_dataset("titanic")
    df = df_full[["survived"] + BASE_FEATURES].copy()
    X, y = df[BASE_FEATURES], df["survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv_5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)

    baseline_model = joblib.load(BASELINE_MODEL_PATH)
    base_metrics = eval_metrics(
        y_test, baseline_model.predict(X_test), baseline_model.predict_proba(X_test)[:, 1]
    )
    print(f"Baseline Saved RF Holdout Accuracy: {base_metrics['accuracy']*100:.2f}% | AUC: {base_metrics['roc_auc']:.4f}")

    base_num = ["age", "sibsp", "parch", "fare"]
    fe_num = ["age", "sibsp", "parch", "fare", "is_child"]
    cat_cols = ["pclass", "sex", "embarked"]

    fe = TitanicFeatureEngineer(add_is_child=True)
    pre_sp = build_preprocessor(fe_num, cat_cols, dense=False)
    pre_dn = build_preprocessor(fe_num, cat_cols, dense=True)

    dummy_cv = cv_eval_full(
        Pipeline([("preprocessor", build_preprocessor(base_num, cat_cols)), ("classifier", DummyClassifier(strategy="most_frequent"))]),
        X_train, y_train, cv_5,
    )
    orig_rf_cv = cv_eval_full(
        Pipeline([("preprocessor", build_preprocessor(base_num, cat_cols)), ("classifier", RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=42))]),
        X_train, y_train, cv_5,
    )
    fe_rf_cv = cv_eval_full(
        Pipeline([("fe", fe), ("preprocessor", pre_sp), ("classifier", RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=42))]),
        X_train, y_train, cv_5,
    )

    search_specs = [
        (
            "Tuned Random Forest",
            Pipeline([("fe", fe), ("preprocessor", pre_sp), ("classifier", RandomForestClassifier(random_state=42))]),
            {
                "classifier__n_estimators": [200, 300, 500, 800],
                "classifier__max_depth": [None, 4, 6, 8, 10, 14],
                "classifier__min_samples_split": [2, 4, 6, 8],
                "classifier__min_samples_leaf": [1, 2, 3, 4, 5],
                "classifier__max_features": ["sqrt", "log2", 0.5, 1.0],
                "classifier__class_weight": [None, "balanced"],
            },
            10,
        ),
        (
            "Tuned Extra Trees",
            Pipeline([("fe", fe), ("preprocessor", pre_sp), ("classifier", ExtraTreesClassifier(random_state=42))]),
            {
                "classifier__n_estimators": [200, 300, 500],
                "classifier__max_depth": [None, 6, 8, 10, 14],
                "classifier__min_samples_split": [2, 4, 6, 8],
                "classifier__min_samples_leaf": [1, 2, 3, 4],
                "classifier__max_features": ["sqrt", "log2", 0.5, 1.0],
                "classifier__class_weight": [None, "balanced"],
            },
            10,
        ),
        (
            "Tuned Gradient Boosting",
            Pipeline([("fe", fe), ("preprocessor", pre_sp), ("classifier", GradientBoostingClassifier(random_state=42))]),
            {
                "classifier__n_estimators": [50, 100, 150, 200, 300],
                "classifier__learning_rate": [0.02, 0.05, 0.08, 0.1, 0.15],
                "classifier__max_depth": [2, 3, 4, 5],
                "classifier__min_samples_leaf": [1, 2, 3, 5, 8],
                "classifier__subsample": [0.7, 0.85, 1.0],
            },
            14,
        ),
        (
            "Tuned HistGradientBoosting",
            Pipeline([("fe", fe), ("preprocessor", pre_dn), ("classifier", HistGradientBoostingClassifier(random_state=42))]),
            {
                "classifier__max_iter": [100, 200, 300],
                "classifier__learning_rate": [0.02, 0.05, 0.1],
                "classifier__max_depth": [3, 4, 6, None],
                "classifier__min_samples_leaf": [5, 10, 20, 30],
                "classifier__l2_regularization": [0.0, 0.1, 1.0, 5.0],
            },
            12,
        ),
        (
            "Tuned SVC (RBF)",
            Pipeline([("fe", fe), ("preprocessor", pre_sp), ("classifier", SVC(kernel="rbf", probability=True, random_state=42))]),
            {
                "classifier__C": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
                "classifier__gamma": ["scale", "auto", 0.01, 0.05, 0.1],
                "classifier__class_weight": [None, "balanced"],
            },
            14,
        ),
        (
            "Tuned Logistic Regression",
            Pipeline([("fe", fe), ("preprocessor", pre_sp), ("classifier", LogisticRegression(max_iter=1000, random_state=42))]),
            {
                "classifier__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
            14,
        ),
    ]

    tuned_summary = []
    fitted = {}
    for name, pipe, params, n_iter in search_specs:
        search = RandomizedSearchCV(
            pipe, param_distributions=params, n_iter=n_iter, scoring="accuracy",
            cv=inner_cv, random_state=42, n_jobs=1,
        )
        nested = cross_val_score(search, X_train, y_train, cv=outer_cv, scoring="accuracy", n_jobs=1)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        cv5 = cv_eval_full(search.best_estimator_, X_train, y_train, cv_5)
        tuned_summary.append({
            "model": name,
            "nested_cv_acc_mean": round(float(nested.mean()), 4),
            "nested_cv_acc_std": round(float(nested.std()), 4),
            **cv5,
        })
        print(f"  {name:26s} | Nested CV: {nested.mean():.4f} +/- {nested.std():.4f} | 5-Fold CV: {cv5['cv_acc_mean']:.4f}")

    top = max(tuned_summary, key=lambda r: (r["nested_cv_acc_mean"], r["cv_auc_mean"]))
    top_est = fitted[top["model"]]
    oof_probs = cross_val_predict(top_est, X_train, y_train, cv=cv_5, method="predict_proba")[:, 1]
    cal_sig = CalibratedClassifierCV(top_est, method="sigmoid", cv=5)
    oof_sig = cross_val_predict(cal_sig, X_train, y_train, cv=cv_5, method="predict_proba")[:, 1]
    print(f"Top CV Candidate: {top['model']} | OOF Brier Raw={brier_score_loss(y_train, oof_probs):.4f}, Sigmoid={brier_score_loss(y_train, oof_sig):.4f}")

    cand_metrics = eval_metrics(y_test, top_est.predict(X_test), top_est.predict_proba(X_test)[:, 1])
    print(f"Locked Holdout -> Baseline RF: {base_metrics['accuracy']*100:.2f}% | Candidate: {cand_metrics['accuracy']*100:.2f}%")

    perm_summary = generate_plots(baseline_model, X_test, y_test, REPORTS_DIR)
    print("Plots refreshed in:", REPORTS_DIR, "| Top feature:", perm_summary[0])
    print("Dummy CV:", dummy_cv["cv_acc_mean"], "| Orig RF CV:", orig_rf_cv["cv_acc_mean"], "| FE RF CV:", fe_rf_cv["cv_acc_mean"])


if __name__ == "__main__":
    main()

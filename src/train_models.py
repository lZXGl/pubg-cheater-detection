"""Train, tune, evaluate, threshold-calibrate, and ablate PUBG cheater detection models.

Streamlined 8-Model Lineup (1 clean row per model, zero duplicate base/SMOTE/tuned clutter):
  - 6 Studied Course Models: DecisionTree (Entropy), DecisionTree (CART / Gini + SMOTE + ccp_alpha),
    RandomForestClassifier, LogisticRegression (SMOTE + GridSearchCV), GaussianNB, BernoulliNB.
  - 2 Bonus B1 Newer Boosted Ensembles (not in course notes): XGBClassifier, LGBMClassifier.
Plus Purified 14-Feature Behavioral Ablation (XGBClassifier + LogisticRegression).
"""

from __future__ import annotations

import json
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    AUDIT_REPORT_PATH,
    DEFAULT_GLOBAL_MATCH_MEANS,
    MODELS_DIR,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    STANDARD_MATCH_TYPES,
    TEST_SIZE,
)
from src.features import (
    AUDIT_ONLY_COLS,
    BEHAVIORAL_NON_RULE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FULL_NUMERIC_FEATURES,
    ID_COLS,
    TARGET_COL,
    build_preprocessor,
)

FULL_FEATURES: list[str] = FULL_NUMERIC_FEATURES + CATEGORICAL_FEATURES
BEHAVIORAL_FEATURES: list[str] = BEHAVIORAL_NON_RULE_NUMERIC_FEATURES + CATEGORICAL_FEATURES

SMOTE_SAMPLING_STRATEGY = 0.10
DEFAULT_THRESHOLD = 0.50
LOW_FALSE_BAN_MIN_PRECISION = 0.99
SPLIT_STRATEGY = "StratifiedGroupKFold(n_splits=5) grouped by matchId"
SELECTION_CRITERION = (
    "3-fold StratifiedGroupKFold training CV F1 (test set reserved for final evaluation only)"
)
PRIMARY_BEHAVIORAL_MODEL_NAME = "XGBClassifier (Behavioral Ablation)"

MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
GRIDSEARCH_RESULTS_PATH = REPORTS_DIR / "gridsearch_results.json"
ABLATION_RESULTS_PATH = REPORTS_DIR / "ablation_results.json"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.parquet"
BEST_MODEL_PATH = MODELS_DIR / "best_cheater_detector.joblib"
BEHAVIORAL_MODEL_PATH = MODELS_DIR / "behavioral_cheater_detector.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return f"prob_{slug}"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_json_safe(payload), fh, indent=2)


def _get_positive_probabilities(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X)[:, 1], dtype=np.float64)
    scores = np.asarray(estimator.decision_function(X), dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(scores, -50.0, 50.0)))


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, float | int]:
    """Compute full binary classification metrics at a specified probability threshold."""
    y_pred = (y_prob >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "fpr": round(fpr, 8),
    }


def extract_feature_importances(pipeline: Any, top_n: int = 15) -> list[dict[str, Any]]:
    """Extract normalized feature importances (or |coef| for linear models) from a pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["clf"]
    feature_names = [str(f) for f in preprocessor.get_feature_names_out()]

    raw_scores: np.ndarray | None = None
    importance_type = "feature_importances"

    if hasattr(clf, "feature_importances_"):
        raw_scores = np.asarray(clf.feature_importances_, dtype=np.float64)
    elif hasattr(clf, "coef_"):
        raw_scores = np.abs(np.asarray(clf.coef_, dtype=np.float64)).ravel()
        importance_type = "abs_coefficient"
    elif hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
        base = clf.calibrated_classifiers_[0].estimator
        if hasattr(base, "coef_"):
            raw_scores = np.abs(np.asarray(base.coef_, dtype=np.float64)).ravel()
            importance_type = "abs_coefficient"

    if raw_scores is None or len(raw_scores) != len(feature_names):
        return []

    total = float(np.sum(raw_scores))
    norm_scores = raw_scores / total if total > 0 else np.zeros_like(raw_scores)
    order = np.argsort(raw_scores)[::-1][:top_n]

    return [
        {
            "rank": rank,
            "feature": feature_names[idx],
            "importance_raw": round(float(raw_scores[idx]), 6),
            "importance_normalized": round(float(norm_scores[idx]), 6),
            "type": importance_type,
        }
        for rank, idx in enumerate(order, start=1)
    ]


def _set_estimator_n_jobs(pipeline: Any, n_jobs: int) -> None:
    clf = pipeline.named_steps.get("clf")
    if clf is not None and "n_jobs" in clf.get_params():
        clf.set_params(n_jobs=n_jobs)


def load_and_split_data(
    path: Path = PROCESSED_DATA_PATH,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load processed parquet and return deterministic ~80/20 matchId-grouped train/test indices."""
    df = pd.read_parquet(path)
    forbidden = set(ID_COLS) | set(AUDIT_ONLY_COLS) | {TARGET_COL, "matchType"}
    assert not (set(FULL_FEATURES) & forbidden), "Forbidden column leaked into FULL_FEATURES."
    assert not (set(BEHAVIORAL_FEATURES) & forbidden), "Forbidden column leaked into BEHAVIORAL_FEATURES."

    y = df[TARGET_COL].astype(np.int8).to_numpy()
    groups = df["matchId"].astype(str).to_numpy()
    indices = np.arange(len(df))
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sgkf.split(indices, y, groups=groups))

    shared_match_ids = len(set(groups[train_idx]) & set(groups[test_idx]))
    assert shared_match_ids == 0, f"Match-ID leakage detected: {shared_match_ids} shared matchIds."
    return df, y, train_idx, test_idx


def build_model_specs(scale_pos_weight: float) -> list[dict[str, Any]]:
    """Define the clean 8-model lineup (6 studied + 2 bonus; 1 row per model)."""
    # Inner tree/boosted estimators use n_jobs=1 so GridSearchCV(n_jobs=-1) parallelizes cleanly without CPU thrashing.
    return [
        # --- 6 Studied Course Models (Rubric Task 4 & Task 5) ---
        {
            "name": "DecisionTree (Entropy)",
            "category": "studied",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "clf",
                        DecisionTreeClassifier(
                            criterion="entropy",
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__max_depth": [8, 14, 20],
                "clf__min_samples_leaf": [1, 5],
            },
        },
        {
            "name": "DecisionTree (CART / Gini)",
            "category": "studied",
            "is_smote": True,
            "pipeline": ImbPipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    (
                        "smote",
                        SMOTE(
                            sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                    (
                        "clf",
                        DecisionTreeClassifier(
                            criterion="gini",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__ccp_alpha": [0.0, 1e-4, 1e-3],
                "clf__max_depth": [12, 20],
            },
        },
        {
            "name": "RandomForestClassifier",
            "category": "studied",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            class_weight="balanced",
                            n_jobs=1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [12, 20],
            },
        },
        {
            "name": "LogisticRegression",
            "category": "studied",
            "is_smote": True,
            "pipeline": ImbPipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    (
                        "smote",
                        SMOTE(
                            sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__C": [0.1, 1.0, 10.0],
            },
        },
        {
            "name": "GaussianNB",
            "category": "studied",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    ("clf", GaussianNB()),
                ]
            ),
            "param_grid": {
                "clf__var_smoothing": np.logspace(0, -9, 10).tolist(),
            },
        },
        {
            "name": "BernoulliNB",
            "category": "studied",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    ("clf", BernoulliNB()),
                ]
            ),
            "param_grid": {
                "clf__alpha": [0.01, 0.1, 1.0, 10.0],
            },
        },
        # --- 2 Bonus B1 Newer Boosted Ensembles (Not in Course Notes) ---
        {
            "name": "XGBClassifier",
            "category": "bonus",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "clf",
                        XGBClassifier(
                            scale_pos_weight=scale_pos_weight,
                            eval_metric="logloss",
                            tree_method="hist",
                            n_jobs=1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [6, 10],
                "clf__learning_rate": [0.05, 0.1],
            },
        },
        {
            "name": "LGBMClassifier",
            "category": "bonus",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "clf",
                        LGBMClassifier(
                            scale_pos_weight=scale_pos_weight,
                            boost_from_average=False,
                            verbose=-1,
                            n_jobs=1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__n_estimators": [150, 300],
                "clf__learning_rate": [0.05, 0.1],
                "clf__num_leaves": [31, 63],
            },
        },
    ]


def compute_grouped_cv_f1(
    pipeline: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    cv: StratifiedGroupKFold,
) -> float:
    """Compute leak-free 3-fold StratifiedGroupKFold mean training F1 grouped by matchId."""
    cv_estimator = clone(pipeline)
    _set_estimator_n_jobs(cv_estimator, 1)
    scores = cross_val_score(
        cv_estimator,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring="f1",
        n_jobs=3,
    )
    return float(np.mean(scores))


def sweep_oof_thresholds(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    *,
    min_precision: float | None = LOW_FALSE_BAN_MIN_PRECISION,
) -> tuple[float, list[dict[str, float | int]], str]:
    """Run leak-free 3-fold matchId-grouped OOF probability predictions on train and select threshold."""
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    oof_estimator = clone(pipeline)
    _set_estimator_n_jobs(oof_estimator, 1)

    oof_prob = cross_val_predict(
        oof_estimator,
        X_train,
        y_train,
        groups=groups,
        cv=cv,
        method="predict_proba",
        n_jobs=3,
    )[:, 1]

    thresholds = np.round(np.arange(0.05, 0.985, 0.01), 2)
    sweep_rows: list[dict[str, float | int]] = []
    for thr in thresholds:
        metrics = evaluate_predictions(y_train, oof_prob, threshold=float(thr))
        sweep_rows.append(
            {
                "threshold": float(thr),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "fpr": metrics["fpr"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "tn": metrics["tn"],
                "fn": metrics["fn"],
            }
        )

    if min_precision is not None:
        qualifying = [r for r in sweep_rows if r["precision"] >= min_precision and r["tp"] > 0]
        if qualifying:
            best_row = max(
                qualifying,
                key=lambda r: (
                    r["f1"],
                    r["recall"],
                    r["precision"],
                    -abs(float(r["threshold"]) - DEFAULT_THRESHOLD),
                ),
            )
            criterion = (
                f"Highest OOF F1 (tie-breaking on Recall, Precision, then closest to {DEFAULT_THRESHOLD:.2f}) "
                f"subject to Precision >= {min_precision:.2f}"
            )
            return float(best_row["threshold"]), sweep_rows, criterion

        fallback = [r for r in sweep_rows if r["precision"] >= 0.95 and r["tp"] > 0]
        if fallback:
            best_row = max(
                fallback,
                key=lambda r: (
                    r["f1"],
                    r["recall"],
                    r["precision"],
                    -abs(float(r["threshold"]) - DEFAULT_THRESHOLD),
                ),
            )
            criterion = (
                f"Fallback: highest OOF F1 (tie-breaking on Recall, Precision, then closest to {DEFAULT_THRESHOLD:.2f}) "
                "subject to Precision >= 0.95"
            )
            return float(best_row["threshold"]), sweep_rows, criterion

    best_row = max(
        sweep_rows,
        key=lambda r: (
            r["f1"],
            r["precision"],
            r["recall"],
            -abs(float(r["threshold"]) - DEFAULT_THRESHOLD),
        ),
    )
    criterion = f"Highest OOF F1 across threshold sweep [0.05, 0.98] (tie-breaking closest to {DEFAULT_THRESHOLD:.2f})"
    return float(best_row["threshold"]), sweep_rows, criterion


def run_behavioral_ablation(
    df: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    train_groups: np.ndarray,
    scale_pos_weight: float,
    winner_test_default: dict[str, Any],
    winner_test_tuned: dict[str, Any],
    winner_name: str,
) -> tuple[dict[str, Any], Pipeline, dict[str, np.ndarray]]:
    """Train & evaluate anti-leakage behavioral-only models (14 non-rule features)."""
    X_beh = df[BEHAVIORAL_FEATURES]
    X_tr = X_beh.iloc[train_idx]
    X_te = X_beh.iloc[test_idx]
    y_tr = y[train_idx]
    y_te = y[test_idx]

    ablation_specs = [
        {
            "name": PRIMARY_BEHAVIORAL_MODEL_NAME,
            "pipeline": Pipeline(
                [
                    (
                        "preprocessor",
                        build_preprocessor(
                            numeric_cols=BEHAVIORAL_NON_RULE_NUMERIC_FEATURES,
                            categorical_cols=CATEGORICAL_FEATURES,
                            scale_numeric=False,
                        ),
                    ),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=300,
                            max_depth=6,
                            learning_rate=0.05,
                            scale_pos_weight=scale_pos_weight,
                            eval_metric="logloss",
                            tree_method="hist",
                            n_jobs=-1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
        {
            "name": "LogisticRegression (Behavioral Ablation)",
            "pipeline": Pipeline(
                [
                    (
                        "preprocessor",
                        build_preprocessor(
                            numeric_cols=BEHAVIORAL_NON_RULE_NUMERIC_FEATURES,
                            categorical_cols=CATEGORICAL_FEATURES,
                            scale_numeric=True,
                        ),
                    ),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
    ]

    model_reports: dict[str, Any] = {}
    pred_probs: dict[str, np.ndarray] = {}
    xgb_behavioral_pipe: Pipeline | None = None

    for spec in ablation_specs:
        name = spec["name"]
        pipe = spec["pipeline"]
        print(f"[Ablation] Training {name} on {len(BEHAVIORAL_FEATURES)} non-rule features...")
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        train_time = time.perf_counter() - t0

        y_prob = _get_positive_probabilities(pipe, X_te)
        pred_probs[name] = y_prob

        metrics_default = evaluate_predictions(y_te, y_prob, threshold=DEFAULT_THRESHOLD)
        oof_thr, _, oof_criterion = sweep_oof_thresholds(
            pipe, X_tr, y_tr, train_groups, min_precision=None
        )
        metrics_oof_tuned = evaluate_predictions(y_te, y_prob, threshold=oof_thr)
        top_importances = extract_feature_importances(pipe, top_n=10)

        print(
            f"  -> {name}: ROC-AUC={metrics_default['roc_auc']:.4f}, "
            f"PR-AUC={metrics_default['pr_auc']:.4f}, "
            f"F1@0.50={metrics_default['f1']:.4f}, "
            f"F1@{oof_thr:.2f}={metrics_oof_tuned['f1']:.4f} ({train_time:.2f}s)"
        )

        model_reports[name] = {
            "train_time_sec": round(train_time, 3),
            "test_metrics_default_threshold": metrics_default,
            "oof_f1_optimal_threshold": oof_thr,
            "oof_threshold_criterion": oof_criterion,
            "test_metrics_oof_optimal_threshold": metrics_oof_tuned,
            "top_10_feature_importances": top_importances,
        }

        if name == PRIMARY_BEHAVIORAL_MODEL_NAME:
            xgb_behavioral_pipe = pipe

    assert xgb_behavioral_pipe is not None
    beh_primary_default = model_reports[PRIMARY_BEHAVIORAL_MODEL_NAME][
        "test_metrics_default_threshold"
    ]
    beh_primary_tuned = model_reports[PRIMARY_BEHAVIORAL_MODEL_NAME][
        "test_metrics_oof_optimal_threshold"
    ]

    ablation_payload = {
        "purpose": (
            "Anti-leakage ablation proving cheaters exhibit detectable indirect behavioral signals "
            "even when every raw and derived feature directly thresholded by CHEATER_RULES is removed."
        ),
        "primary_behavioral_model": PRIMARY_BEHAVIORAL_MODEL_NAME,
        "behavioral_numeric_features": BEHAVIORAL_NON_RULE_NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "excluded_rule_features": [
            f for f in FULL_NUMERIC_FEATURES if f not in BEHAVIORAL_NON_RULE_NUMERIC_FEATURES
        ],
        "split_sizes": {
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "test_cheaters": int(y_te.sum()),
        },
        "models": model_reports,
        "full_vs_behavioral_comparison": {
            "full_winner_model": winner_name,
            "behavioral_primary_model": PRIMARY_BEHAVIORAL_MODEL_NAME,
            "full_winner_default_roc_auc": winner_test_default["roc_auc"],
            "full_winner_default_pr_auc": winner_test_default["pr_auc"],
            "full_winner_default_f1": winner_test_default["f1"],
            "full_winner_tuned_f1": winner_test_tuned["f1"],
            "behavioral_xgb_roc_auc": beh_primary_default["roc_auc"],
            "behavioral_xgb_pr_auc": beh_primary_default["pr_auc"],
            "behavioral_xgb_f1_default_0_50": beh_primary_default["f1"],
            "behavioral_xgb_f1_oof_optimal": beh_primary_tuned["f1"],
            "roc_auc_drop": round(
                float(winner_test_default["roc_auc"] - beh_primary_default["roc_auc"]), 6
            ),
            "pr_auc_drop": round(
                float(winner_test_default["pr_auc"] - beh_primary_default["pr_auc"]), 6
            ),
        },
    }
    return ablation_payload, xgb_behavioral_pipe, pred_probs


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    warnings.filterwarnings(
        "ignore",
        message=".*'C' was deprecated in version 1.10.*",
        category=FutureWarning,
    )
    overall_start = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PUBG Cheater Detection: Clean 8-Model Lineup (6 Studied + 2 Bonus) ===")
    df, y, train_idx, test_idx = load_and_split_data()

    all_groups = df["matchId"].astype(str).to_numpy()
    train_groups = all_groups[train_idx]
    test_groups = all_groups[test_idx]
    shared_match_ids = len(set(train_groups) & set(test_groups))
    assert shared_match_ids == 0, f"Match-ID leakage detected: {shared_match_ids} shared matchIds."

    X_full = df[FULL_FEATURES]
    X_train = X_full.iloc[train_idx]
    X_test = X_full.iloc[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    n_train_pos = int(y_train.sum())
    n_train_neg = int(len(y_train) - n_train_pos)
    n_test_pos = int(y_test.sum())
    n_test_neg = int(len(y_test) - n_test_pos)
    scale_pos_weight = float(n_train_neg / n_train_pos)

    print(
        f"Dataset loaded: {len(df):,} rows | Split: {SPLIT_STRATEGY} (shared matchIds={shared_match_ids}) | "
        f"Train: {len(y_train):,} (legit={n_train_neg:,}, flagged={n_train_pos:,}, matches={len(set(train_groups)):,}) | "
        f"Test: {len(y_test):,} (legit={n_test_neg:,}, flagged={n_test_pos:,}, matches={len(set(test_groups)):,}) | "
        f"scale_pos_weight={scale_pos_weight:.4f}"
    )

    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    fitted_models: dict[str, dict[str, Any]] = {}
    smote_summary: dict[str, Any] = {
        "sampling_strategy": SMOTE_SAMPLING_STRATEGY,
        "train_counts_before": {"0": n_train_neg, "1": n_train_pos},
        "models_evaluated_with_smote": [],
    }
    gridsearch_report: dict[str, Any] = {
        "cv_config": {
            "cv_splitter": "StratifiedGroupKFold",
            "group_column": "matchId",
            "n_splits": 3,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "scoring": "f1",
            "n_jobs": -1,
        },
        "models": {},
    }

    # --- Phase 1: Train & Tune All 8 Models (3-Fold Match-Grouped CV on Train ONLY) ---
    print(
        "\n--- Phase 1: Training & Match-Grouped GridSearchCV for All 8 Models "
        "(6 Studied + 2 Bonus; Test Set Untouched) ---"
    )
    for spec in build_model_specs(scale_pos_weight):
        name = spec["name"]
        category = spec["category"]
        pipe = spec["pipeline"]
        param_grid = spec.get("param_grid")
        is_full_train = True
        scope_tag = "FULL"

        X_fit = X_train
        y_fit = y_train
        groups_fit = train_groups

        if param_grid:
            print(f"  [{category:7s}|{scope_tag:4s}] GridSearchCV {name}: grid={param_grid} ...")
            gs = GridSearchCV(
                estimator=pipe,
                param_grid=param_grid,
                scoring="f1",
                cv=cv,
                n_jobs=-1,
                refit=True,
                return_train_score=False,
            )
            t0 = time.perf_counter()
            gs.fit(X_fit, y_fit, groups=groups_fit)
            search_time = time.perf_counter() - t0

            best_pipe = gs.best_estimator_
            _set_estimator_n_jobs(best_pipe, -1)

            cv_res = gs.cv_results_
            cv_summary: list[dict[str, Any]] = []
            for idx in range(len(cv_res["params"])):
                cv_summary.append(
                    {
                        "rank": int(cv_res["rank_test_score"][idx]),
                        "params": cv_res["params"][idx],
                        "mean_test_f1": round(float(cv_res["mean_test_score"][idx]), 6),
                        "std_test_f1": round(float(cv_res["std_test_score"][idx]), 6),
                        "mean_fit_time_sec": round(float(cv_res["mean_fit_time"][idx]), 3),
                    }
                )
            cv_summary.sort(key=lambda r: r["rank"])

            fitted_pipe = best_pipe
            cv_f1 = float(gs.best_score_)
            train_time = float(gs.refit_time_)
            best_params = gs.best_params_
            gs_meta: dict[str, Any] | None = {
                "base_model": name,
                "category": category,
                "train_rows": int(len(y_fit)),
                "param_grid": param_grid,
                "best_params": best_params,
                "best_cv_f1": round(cv_f1, 6),
                "refit_time_sec": round(train_time, 3),
                "total_search_time_sec": round(search_time, 3),
                "cv_results_summary": cv_summary,
            }
            print(
                f"    -> {name:28s} | 3-Fold Grouped CV F1={cv_f1:.4f} | "
                f"best={best_params} (refit={train_time:.2f}s, search={search_time:.1f}s)"
            )
        else:
            cv_f1 = compute_grouped_cv_f1(pipe, X_fit, y_fit, groups_fit, cv)
            t0 = time.perf_counter()
            pipe.fit(X_fit, y_fit)
            train_time = time.perf_counter() - t0
            fitted_pipe = pipe
            best_params = {}
            gs_meta = None
            print(
                f"  [{category:7s}|{scope_tag:4s}] {name:28s} | 3-Fold Grouped CV F1={cv_f1:.4f} | "
                f"fit={train_time:6.2f}s"
            )

        if spec.get("is_smote"):
            smote_step = fitted_pipe.named_steps["smote"]
            added_pos = int(smote_step.sampling_strategy_[1])
            after_pos = n_train_pos + added_pos
            smote_summary["train_counts_after"] = {"0": n_train_neg, "1": after_pos}
            smote_summary["synthetic_cheaters_added"] = added_pos
            smote_summary["total_resampled_train_rows"] = n_train_neg + after_pos
            smote_summary["models_evaluated_with_smote"].append(name)
            print(
                f"    [SMOTE] {name}: train class counts { {0: n_train_neg, 1: n_train_pos} } "
                f"-> { {0: n_train_neg, 1: after_pos} } (+{added_pos:,} synthetic flagged rows)"
            )

        fitted_models[name] = {
            "pipeline": fitted_pipe,
            "category": category,
            "cv_f1": round(cv_f1, 6),
            "train_time_sec": round(train_time, 3),
            "is_tuned": bool(param_grid),
            "is_full_train": is_full_train,
            "best_params": best_params,
            "gs_meta": gs_meta,
        }

    # --- Phase 2: Strict CV-Only Winner Selection & Match-Grouped OOF Threshold Tuning ---
    print("\n--- Phase 2: Strict CV-Only Winner Selection & Match-Grouped OOF Threshold Tuning ---")
    full_train_candidates = [
        (name, entry) for name, entry in fitted_models.items() if entry["is_full_train"]
    ]
    winner_name, winner_entry = max(
        full_train_candidates,
        key=lambda item: (float(item[1]["cv_f1"]), item[0]),
    )
    winner_pipe = winner_entry["pipeline"]

    tuned_threshold, oof_sweep_rows, threshold_criterion = sweep_oof_thresholds(
        winner_pipe,
        X_train,
        y_train,
        train_groups,
        min_precision=LOW_FALSE_BAN_MIN_PRECISION,
    )
    print(
        f"Winner selected strictly via training CV F1 (test set untouched): {winner_name} "
        f"(3-fold StratifiedGroupKFold CV F1 = {winner_entry['cv_f1']:.6f}, "
        f"OOF-tuned threshold = {tuned_threshold:.2f})"
    )

    # --- Phase 3: Single Final Evaluation on Reserved Match-Grouped Test Set ---
    print("\n--- Phase 3: Final Evaluation on Reserved Match-Grouped Test Set (Evaluated Once) ---")
    comparison_rows: list[dict[str, Any]] = []
    test_probs_df_data: dict[str, Any] = {"y_true": y_test.astype(np.int8)}
    prediction_col_map: dict[str, str] = {}

    for name, entry in fitted_models.items():
        pipe = entry["pipeline"]
        y_prob = _get_positive_probabilities(pipe, X_test)
        metrics = evaluate_predictions(y_test, y_prob, threshold=DEFAULT_THRESHOLD)
        entry["metrics"] = metrics
        entry["y_prob"] = y_prob

        col_slug = _slugify(name)
        test_probs_df_data[col_slug] = y_prob.astype(np.float64)
        prediction_col_map[name] = col_slug

        comparison_rows.append(
            {
                "model_name": name,
                "category": entry["category"],
                "cv_f1": entry["cv_f1"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "tn": metrics["tn"],
                "fn": metrics["fn"],
                "fpr": metrics["fpr"],
                "train_time_sec": entry["train_time_sec"],
            }
        )

        if entry["gs_meta"] is not None:
            gs_meta = dict(entry["gs_meta"])
            gs_meta["test_metrics_default_0_50"] = metrics
            gridsearch_report["models"][name] = gs_meta

        print(
            f"  [{entry['category']:7s}] {name:28s} | CV_F1={entry['cv_f1']:.4f} | "
            f"Test_F1={metrics['f1']:.4f} | P={metrics['precision']:.4f} | "
            f"R={metrics['recall']:.4f} | ROC={metrics['roc_auc']:.4f} | "
            f"PR={metrics['pr_auc']:.4f} | FP={metrics['fp']:5d}"
        )

    _write_json(GRIDSEARCH_RESULTS_PATH, gridsearch_report)

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df["_is_winner"] = (comparison_df["model_name"] == winner_name).astype(int)
    comparison_df = comparison_df.sort_values(
        by=["cv_f1", "_is_winner", "f1", "pr_auc", "roc_auc", "fpr"],
        ascending=[False, False, False, False, False, True],
    ).drop(columns=["_is_winner"])
    comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    winner_test_default = winner_entry["metrics"]
    winner_y_prob_test = winner_entry["y_prob"]
    winner_test_tuned = evaluate_predictions(y_test, winner_y_prob_test, threshold=tuned_threshold)

    print(f"\nFinal Reserved Test Evaluation for CV-Selected Winner ({winner_name}):")
    print(
        f"  Default (0.50) -> Acc={winner_test_default['accuracy']:.5f}, "
        f"P={winner_test_default['precision']:.4f}, R={winner_test_default['recall']:.4f}, "
        f"F1={winner_test_default['f1']:.4f}, ROC={winner_test_default['roc_auc']:.5f}, "
        f"PR={winner_test_default['pr_auc']:.5f}, TP={winner_test_default['tp']}, "
        f"FP={winner_test_default['fp']}, FN={winner_test_default['fn']}, FPR={winner_test_default['fpr']:.6f}"
    )
    print(
        f"  Tuned ({tuned_threshold:.2f})   -> Acc={winner_test_tuned['accuracy']:.5f}, "
        f"P={winner_test_tuned['precision']:.4f}, R={winner_test_tuned['recall']:.4f}, "
        f"F1={winner_test_tuned['f1']:.4f}, ROC={winner_test_tuned['roc_auc']:.5f}, "
        f"PR={winner_test_tuned['pr_auc']:.5f}, TP={winner_test_tuned['tp']}, "
        f"FP={winner_test_tuned['fp']}, FN={winner_test_tuned['fn']}, FPR={winner_test_tuned['fpr']:.6f}"
    )

    # --- Phase 4: Anti-Leakage Behavioral Ablation ---
    print("\n--- Phase 4: Anti-Leakage Behavioral Ablation (Purified 14 Non-Rule Features) ---")
    ablation_payload, behavioral_pipe, ablation_probs = run_behavioral_ablation(
        df=df,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
        train_groups=train_groups,
        scale_pos_weight=scale_pos_weight,
        winner_test_default=winner_test_default,
        winner_test_tuned=winner_test_tuned,
        winner_name=winner_name,
    )
    _write_json(ABLATION_RESULTS_PATH, ablation_payload)

    for abl_name, abl_prob in ablation_probs.items():
        col_slug = _slugify(abl_name)
        test_probs_df_data[col_slug] = abl_prob.astype(np.float64)
        prediction_col_map[abl_name] = col_slug

    # Persist float64 test predictions parquet for full-precision AUC recomputation & plotting
    pd.DataFrame(test_probs_df_data).to_parquet(TEST_PREDICTIONS_PATH, index=False)

    # --- Phase 5: Persist Final Models & Metadata ---
    print("\n--- Phase 5: Persisting Models & Metadata ---")
    joblib.dump(winner_pipe, BEST_MODEL_PATH, compress=3)
    joblib.dump(behavioral_pipe, BEHAVIORAL_MODEL_PATH, compress=3)

    winner_importances = extract_feature_importances(winner_pipe, top_n=20)
    full_transformed_features = [
        str(f) for f in winner_pipe.named_steps["preprocessor"].get_feature_names_out()
    ]
    behavioral_transformed_features = [
        str(f) for f in behavioral_pipe.named_steps["preprocessor"].get_feature_names_out()
    ]
    if AUDIT_REPORT_PATH.exists():
        audit_json = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8"))
        global_match_means = audit_json.get("global_match_means", DEFAULT_GLOBAL_MATCH_MEANS)
    else:
        global_match_means = dict(DEFAULT_GLOBAL_MATCH_MEANS)

    beh_primary_thr = float(
        ablation_payload["models"][PRIMARY_BEHAVIORAL_MODEL_NAME]["oof_f1_optimal_threshold"]
    )

    metadata_payload = {
        "split_strategy": SPLIT_STRATEGY,
        "shared_match_ids_between_train_test": shared_match_ids,
        "selection_criterion": SELECTION_CRITERION,
        "total_models": len(fitted_models),
        "studied_models_count": sum(1 for e in fitted_models.values() if e["category"] == "studied"),
        "bonus_models_count": sum(1 for e in fitted_models.values() if e["category"] == "bonus"),
        "winner_model_name": winner_name,
        "winner_category": winner_entry["category"],
        "winner_best_params": winner_entry.get("best_params", {}),
        "winner_best_cv_f1": winner_entry["cv_f1"],
        "winner_selection_justification": (
            f"Selected {winner_name} strictly via highest 3-fold StratifiedGroupKFold (matchId-grouped) "
            f"training CV F1 ({winner_entry['cv_f1']:.4f}), with test set reserved for a single final evaluation: "
            f"Test F1={winner_test_default['f1']:.4f} @ 0.50 -> {winner_test_tuned['f1']:.4f} @ OOF-tuned "
            f"{tuned_threshold:.2f} (Precision={winner_test_tuned['precision']:.4f}, "
            f"Recall={winner_test_tuned['recall']:.4f}, ROC-AUC={winner_test_tuned['roc_auc']:.5f}, "
            f"PR-AUC={winner_test_tuned['pr_auc']:.4f}, FP={winner_test_tuned['fp']} / {n_test_neg:,} clean rows)."
        ),
        "behavioral_model_name": PRIMARY_BEHAVIORAL_MODEL_NAME,
        "behavioral_tuned_threshold": beh_primary_thr,
        "standard_match_types": list(STANDARD_MATCH_TYPES),
        "global_match_means": global_match_means,
        "default_threshold": DEFAULT_THRESHOLD,
        "tuned_threshold": tuned_threshold,
        "threshold_selection_criterion": threshold_criterion,
        "winner_test_metrics_default_threshold": winner_test_default,
        "winner_test_metrics_tuned_threshold": winner_test_tuned,
        "oof_threshold_sweep": oof_sweep_rows,
        "dataset_split": {
            "split_strategy": SPLIT_STRATEGY,
            "shared_match_ids_between_train_test": shared_match_ids,
            "train_unique_match_ids": int(len(set(train_groups))),
            "test_unique_match_ids": int(len(set(test_groups))),
            "total_rows": int(len(df)),
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "train_legitimate": n_train_neg,
            "train_cheaters": n_train_pos,
            "test_legitimate": n_test_neg,
            "test_cheaters": n_test_pos,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "scale_pos_weight": round(scale_pos_weight, 6),
        },
        "smote_summary": smote_summary,
        "full_numeric_features": FULL_NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "full_input_features": FULL_FEATURES,
        "full_transformed_feature_names": full_transformed_features,
        "behavioral_numeric_features": BEHAVIORAL_NON_RULE_NUMERIC_FEATURES,
        "behavioral_input_features": BEHAVIORAL_FEATURES,
        "behavioral_transformed_feature_names": behavioral_transformed_features,
        "top_feature_importances": winner_importances,
        "ablation_summary": ablation_payload["full_vs_behavioral_comparison"],
        "test_prediction_columns": prediction_col_map,
        "artifact_paths": {
            "best_model": str(BEST_MODEL_PATH.relative_to(BEST_MODEL_PATH.parent.parent)),
            "behavioral_model": str(BEHAVIORAL_MODEL_PATH.relative_to(BEHAVIORAL_MODEL_PATH.parent.parent)),
            "model_comparison_csv": str(MODEL_COMPARISON_PATH.relative_to(MODEL_COMPARISON_PATH.parent.parent)),
            "gridsearch_results_json": str(GRIDSEARCH_RESULTS_PATH.relative_to(GRIDSEARCH_RESULTS_PATH.parent.parent)),
            "ablation_results_json": str(ABLATION_RESULTS_PATH.relative_to(ABLATION_RESULTS_PATH.parent.parent)),
            "test_predictions_parquet": str(TEST_PREDICTIONS_PATH.relative_to(TEST_PREDICTIONS_PATH.parent.parent)),
        },
        "total_pipeline_runtime_sec": round(time.perf_counter() - overall_start, 2),
    }
    _write_json(MODEL_METADATA_PATH, metadata_payload)

    print(f"\n=== Completed cleanly in {time.perf_counter() - overall_start:.1f}s ===")
    print(f"Saved: {MODEL_COMPARISON_PATH}")
    print(f"Saved: {GRIDSEARCH_RESULTS_PATH}")
    print(f"Saved: {ABLATION_RESULTS_PATH}")
    print(f"Saved: {TEST_PREDICTIONS_PATH}")
    print(f"Saved: {BEST_MODEL_PATH}")
    print(f"Saved: {BEHAVIORAL_MODEL_PATH}")
    print(f"Saved: {MODEL_METADATA_PATH}")


if __name__ == "__main__":
    main()

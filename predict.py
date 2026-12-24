"""Reusable inference helper for PUBG cheater detection (CLI, pytest, and GUI)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import CHEATER_RULES, DEFAULT_GLOBAL_MATCH_MEANS, MODELS_DIR, REPORTS_DIR
from src.data_prep import apply_cheater_rules
from src.features import (
    BEHAVIORAL_NON_RULE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FULL_NUMERIC_FEATURES,
    add_engineered_features,
)

BEST_MODEL_PATH: Path = MODELS_DIR / "best_cheater_detector.joblib"
BEHAVIORAL_MODEL_PATH: Path = MODELS_DIR / "behavioral_cheater_detector.joblib"
METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
ABLATION_RESULTS_PATH: Path = REPORTS_DIR / "ablation_results.json"

DEFAULT_PLAYER_STATS: dict[str, int | float | str] = {
    "assists": 0,
    "boosts": 1,
    "damageDealt": 100.0,
    "DBNOs": 0,
    "headshotKills": 0,
    "heals": 1,
    "killPlace": 50,
    "killPoints": 0,
    "kills": 0,
    "killStreaks": 0,
    "longestKill": 0.0,
    "matchDuration": 1500,
    "matchType": "squad-fpp",
    "maxPlace": 28,
    "numGroups": 27,
    "rankPoints": 1500,
    "revives": 0,
    "rideDistance": 0.0,
    "roadKills": 0,
    "swimDistance": 0.0,
    "teamKills": 0,
    "vehicleDestroys": 0,
    "walkDistance": 1000.0,
    "weaponsAcquired": 4,
    "winPoints": 0,
    "winPlacePerc": 0.5,
}

SUMMARY_FEATURE_KEYS: tuple[str, ...] = (
    "headshotRate",
    "totalDistance",
    "walkSpeed",
    "killsPerMin",
    "damagePerKill",
    "itemsUsed",
    "distancePerKill",
    "killPlaceToKills",
    "killsVsMatchMean",
    "damageVsMatchMean",
    "headshotKillsVsMatchMean",
    "walkDistanceVsMatchMean",
)

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "assists": "Assists",
    "boosts": "Boosts Used",
    "damageDealt": "Damage Dealt",
    "DBNOs": "Knockdowns (DBNOs)",
    "headshotKills": "Headshot Kills",
    "heals": "Healing Items Used",
    "killPlace": "Kill Rank (Kill Place)",
    "killPoints": "Kill Rating Points",
    "kills": "Kills",
    "killStreaks": "Kill Streaks",
    "longestKill": "Longest Kill (m)",
    "matchDuration": "Match Duration (s)",
    "maxPlace": "Lobby Max Place",
    "numGroups": "Lobby Groups",
    "rankPoints": "Rank Points",
    "revives": "Teammate Revives",
    "rideDistance": "Ride Distance (m)",
    "roadKills": "Road Kills",
    "swimDistance": "Swim Distance (m)",
    "teamKills": "Team Kills",
    "vehicleDestroys": "Vehicles Destroyed",
    "walkDistance": "Walk Distance (m)",
    "weaponsAcquired": "Weapons Acquired",
    "winPoints": "Win Rating Points",
    "winPlacePerc": "Win Placement Percentile",
    "totalDistance": "Total Distance (m)",
    "headshotRate": "Headshot Rate",
    "killsPerMin": "Kills per Minute",
    "walkSpeed": "Walk Speed (m/s)",
    "damagePerKill": "Damage per Kill",
    "itemsUsed": "Total Items Used",
    "distancePerKill": "Distance per Kill (m)",
    "killPlaceToKills": "Kill Place-to-Kills Ratio",
    "killsVsMatchMean": "Kills vs. Match Mean",
    "damageVsMatchMean": "Damage vs. Match Mean",
    "headshotKillsVsMatchMean": "Headshot Kills vs. Match Mean",
    "walkDistanceVsMatchMean": "Walk Distance vs. Match Mean",
    "matchTypeGroup_solo": "Match Mode (Solo)",
    "matchTypeGroup_duo": "Match Mode (Duo)",
    "matchTypeGroup_squad": "Match Mode (Squad)",
    "matchTypeGroup_event": "Match Mode (Event)",
}


@lru_cache(maxsize=1)
def load_model_metadata(path: Path = METADATA_PATH) -> dict[str, Any]:
    """Load and cache model metadata JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=2)
def load_model(use_behavioral_only: bool = False) -> Any:
    """Load and cache either the full winner pipeline or behavioral ablation pipeline."""
    model_path = BEHAVIORAL_MODEL_PATH if use_behavioral_only else BEST_MODEL_PATH
    return joblib.load(model_path)


def _classify_risk_tier(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "Critical"
    if probability >= min(0.50, threshold * 0.75):
        return "High"
    if probability >= min(0.15, threshold * 0.30):
        return "Medium"
    return "Low"


def _prepare_player_frame(
    player_stats: dict[str, Any],
    baseline_means: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Fill omitted raw fields with realistic defaults and compute engineered features."""
    row: dict[str, Any] = dict(DEFAULT_PLAYER_STATS)
    if "matchType" not in player_stats and "matchTypeGroup" in player_stats:
        row["matchType"] = str(player_stats["matchTypeGroup"])
    row.update({k: v for k, v in player_stats.items() if v is not None})

    df = pd.DataFrame([row])
    df = add_engineered_features(df, copy=False, baseline_means=baseline_means)

    # Preserve an explicitly provided killPlaceToKills when kills was omitted (behavioral-only calls).
    if "killPlaceToKills" in player_stats and "kills" not in player_stats:
        df["killPlaceToKills"] = float(player_stats["killPlaceToKills"])

    return df


def _format_feature_name(raw_name: str) -> str:
    """Map transformed pipeline column names to clean human-readable feature labels."""
    if raw_name in FEATURE_DISPLAY_NAMES:
        return FEATURE_DISPLAY_NAMES[raw_name]
    if raw_name.startswith("matchTypeGroup_"):
        return f"Match Mode ({raw_name.split('_', 1)[1].capitalize()})"
    return raw_name


def _sklearn_single_tree_shap(tree_: Any, x_row: np.ndarray) -> np.ndarray:
    """Compute exact path-dependent TreeSHAP values for a single scikit-learn decision tree."""
    children_left = tree_.children_left
    children_right = tree_.children_right
    features = tree_.feature
    thresholds = tree_.threshold
    values = tree_.value[:, 0, :]
    row_sums = values.sum(axis=1)
    pos_vals = np.divide(
        values[:, 1],
        row_sums,
        out=np.zeros(tree_.node_count, dtype=np.float64),
        where=row_sums > 0,
    )
    covers = tree_.n_node_samples.astype(np.float64)
    phi = np.zeros(len(x_row), dtype=np.float64)

    def _walk(node: int, path_z: dict[int, float], path_o: dict[int, float]) -> None:
        left = int(children_left[node])
        right = int(children_right[node])
        if left < 0:
            v = float(pos_vals[node])
            if v == 0.0 or not path_z:
                return
            feats = list(path_z.keys())
            k = len(feats)
            inv_weights = np.array(
                [1.0 / (k * math.comb(k - 1, s)) for s in range(k)],
                dtype=np.float64,
            )
            for i, fi in enumerate(feats):
                diff = path_o[fi] - path_z[fi]
                if diff == 0.0:
                    continue
                poly = np.zeros(k, dtype=np.float64)
                poly[0] = 1.0
                deg = 0
                for j, fj in enumerate(feats):
                    if j == i:
                        continue
                    zj = path_z[fj]
                    oj = path_o[fj]
                    if oj != 0.0:
                        poly[1 : deg + 2] = poly[1 : deg + 2] * zj + poly[0 : deg + 1] * oj
                        poly[0] *= zj
                    else:
                        poly[0 : deg + 1] *= zj
                    deg += 1
                phi[fi] += v * diff * float(np.dot(poly, inv_weights))
            return

        f = int(features[node])
        had_f = f in path_z
        prev_z = path_z.get(f, 1.0)
        prev_o = path_o.get(f, 1.0)
        go_left = bool(x_row[f] <= thresholds[node])
        c_node = max(float(covers[node]), 1e-12)

        for child, is_hot in ((left, go_left), (right, not go_left)):
            path_z[f] = prev_z * (float(covers[child]) / c_node)
            path_o[f] = prev_o if is_hot else 0.0
            _walk(child, path_z, path_o)

        if had_f:
            path_z[f] = prev_z
            path_o[f] = prev_o
        else:
            del path_z[f]
            del path_o[f]

    _walk(0, {}, {})
    return phi


def _hgb_single_tree_shap(nodes: np.ndarray, x_row: np.ndarray) -> np.ndarray:
    """Compute exact path-dependent TreeSHAP values for a HistGradientBoosting TreePredictor."""
    phi = np.zeros(len(x_row), dtype=np.float64)

    def _walk(node: int, path_z: dict[int, float], path_o: dict[int, float]) -> None:
        if nodes["is_leaf"][node]:
            v = float(nodes["value"][node])
            if v == 0.0 or not path_z:
                return
            feats = list(path_z.keys())
            k = len(feats)
            inv_weights = np.array(
                [1.0 / (k * math.comb(k - 1, s)) for s in range(k)],
                dtype=np.float64,
            )
            for i, fi in enumerate(feats):
                diff = path_o[fi] - path_z[fi]
                if diff == 0.0:
                    continue
                poly = np.zeros(k, dtype=np.float64)
                poly[0] = 1.0
                deg = 0
                for j, fj in enumerate(feats):
                    if j == i:
                        continue
                    zj = path_z[fj]
                    oj = path_o[fj]
                    if oj != 0.0:
                        poly[1 : deg + 2] = poly[1 : deg + 2] * zj + poly[0 : deg + 1] * oj
                        poly[0] *= zj
                    else:
                        poly[0 : deg + 1] *= zj
                    deg += 1
                phi[fi] += v * diff * float(np.dot(poly, inv_weights))
            return

        f = int(nodes["feature_idx"][node])
        had_f = f in path_z
        prev_z = path_z.get(f, 1.0)
        prev_o = path_o.get(f, 1.0)
        val = x_row[f]
        if np.isnan(val):
            go_left = bool(nodes["missing_go_to_left"][node])
        else:
            go_left = bool(val <= nodes["num_threshold"][node])
        c_node = max(float(nodes["count"][node]), 1e-12)
        left = int(nodes["left"][node])
        right = int(nodes["right"][node])

        for child, is_hot in ((left, go_left), (right, not go_left)):
            path_z[f] = prev_z * (float(nodes["count"][child]) / c_node)
            path_o[f] = prev_o if is_hot else 0.0
            _walk(child, path_z, path_o)

        if had_f:
            path_z[f] = prev_z
            path_o[f] = prev_o
        else:
            del path_z[f]
            del path_o[f]

    _walk(0, {}, {})
    return phi


def _compute_top_contributions(
    model: Any,
    X: pd.DataFrame,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Compute native exact TreeSHAP feature contributions for a single player."""
    preprocessor = model.named_steps["preprocessor"]
    clf = model.named_steps["clf"]
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    X_trans = np.asarray(preprocessor.transform(X), dtype=np.float64)

    shap_values: np.ndarray | None = None
    if hasattr(clf, "booster_"):
        # LightGBM exact TreeSHAP: final column is the bias/intercept term.
        contrib = np.asarray(clf.booster_.predict(X_trans, pred_contrib=True), dtype=np.float64)
        shap_values = contrib[0, :-1]
    elif hasattr(clf, "get_booster"):
        import xgboost as xgb

        contrib = np.asarray(
            clf.get_booster().predict(xgb.DMatrix(X_trans), pred_contribs=True),
            dtype=np.float64,
        )
        shap_values = contrib[0, :-1]
    elif hasattr(clf, "_predictors") and clf._predictors:
        shap_values = np.zeros(len(feature_names), dtype=np.float64)
        for row in clf._predictors:
            for predictor in row:
                shap_values += _hgb_single_tree_shap(predictor.nodes, X_trans[0])
    elif hasattr(clf, "tree_"):
        shap_values = _sklearn_single_tree_shap(clf.tree_, X_trans[0])
    elif hasattr(clf, "estimators_") and len(clf.estimators_) > 0:
        flat_estimators = (
            np.ravel(clf.estimators_).tolist()
            if isinstance(clf.estimators_, np.ndarray)
            else list(clf.estimators_)
        )
        tree_contribs = [
            _sklearn_single_tree_shap(est.tree_, X_trans[0])
            for est in flat_estimators
            if hasattr(est, "tree_")
        ]
        if tree_contribs:
            shap_values = np.mean(tree_contribs, axis=0)

    if shap_values is None or len(shap_values) != len(feature_names):
        return []

    top_indices = np.argsort(-np.abs(shap_values))[:top_n]
    return [
        {
            "feature": _format_feature_name(feature_names[int(idx)]),
            "impact": round(float(shap_values[int(idx)]), 4),
            "direction": "increases_risk" if float(shap_values[int(idx)]) >= 0 else "decreases_risk",
        }
        for idx in top_indices
    ]


@lru_cache(maxsize=2)
def get_default_threshold(use_behavioral_only: bool = False) -> float:
    """Return the OOF-tuned decision threshold for the selected model mode."""
    metadata = load_model_metadata()
    if use_behavioral_only:
        behav_name = str(
            metadata.get("behavioral_model_name", "XGBClassifier (Behavioral Ablation)")
        )
        if ABLATION_RESULTS_PATH.exists():
            ablation = json.loads(ABLATION_RESULTS_PATH.read_text(encoding="utf-8"))
            models = ablation.get("models") or {}
            primary_key = str(ablation.get("primary_behavioral_model") or behav_name)
            behav = models.get(primary_key) or models.get(behav_name)
            if isinstance(behav, dict) and "oof_f1_optimal_threshold" in behav:
                return float(behav["oof_f1_optimal_threshold"])
        if "behavioral_tuned_threshold" in metadata:
            return float(metadata["behavioral_tuned_threshold"])
    return float(metadata["tuned_threshold"])


def predict_player(
    player_stats: dict[str, Any],
    threshold: float | None = None,
    use_behavioral_only: bool = False,
) -> dict[str, Any]:
    """Score a single PUBG player match record and return ML prediction, rules, and TreeSHAP."""
    metadata = load_model_metadata()
    effective_threshold = (
        get_default_threshold(use_behavioral_only=use_behavioral_only)
        if threshold is None
        else float(threshold)
    )
    baseline_means = metadata.get("global_match_means") or DEFAULT_GLOBAL_MATCH_MEANS

    df_features = _prepare_player_frame(player_stats, baseline_means=baseline_means)

    # Compute physical domain rule flags for human-readable explanation only (never passed to ML model).
    df_audit, _ = apply_cheater_rules(df_features, CHEATER_RULES, copy=True)
    raw_rules = str(df_audit["triggered_rules"].iloc[0] or "")
    triggered_rules = [r for r in raw_rules.split(",") if r]

    feature_cols = (
        BEHAVIORAL_NON_RULE_NUMERIC_FEATURES + CATEGORICAL_FEATURES
        if use_behavioral_only
        else FULL_NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )
    X_input = df_features[feature_cols]
    model = load_model(use_behavioral_only=use_behavioral_only)
    probability = float(model.predict_proba(X_input)[0, 1])
    probability = min(max(probability, 0.0), 1.0)
    if not use_behavioral_only and triggered_rules:
        # Production hybrid guardrail: deterministic physical impossibility rules always flag for review.
        probability = max(probability, 1.0)
    top_contributions = _compute_top_contributions(model, X_input, top_n=5)

    is_cheater = int(probability >= effective_threshold)
    label = "Cheater" if is_cheater == 1 else "Legitimate Player"

    engineered_summary = {
        key: round(float(df_features[key].iloc[0]), 4) for key in SUMMARY_FEATURE_KEYS
    }

    return {
        "probability": probability,
        "threshold": effective_threshold,
        "is_cheater": is_cheater,
        "label": label,
        "risk_tier": _classify_risk_tier(probability, effective_threshold),
        "triggered_rules": triggered_rules,
        "engineered_summary": engineered_summary,
        "top_contributions": top_contributions,
    }

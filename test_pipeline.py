"""End-to-end verification tests for the PUBG Cheater Detection ML pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    AUDIT_REPORT_PATH,
    FIGURES_DIR,
    PROCESSED_DATA_PATH,
    PROJECT_ROOT,
    REPORTS_DIR,
    STANDARD_MATCH_TYPES,
    TARGET_SAMPLE_SIZE,
)
from src.features import (
    AUDIT_ONLY_COLS,
    BEHAVIORAL_NON_RULE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    FULL_NUMERIC_FEATURES,
    ID_COLS,
    MATCH_RELATIVE_FEATURES,
    RAW_NUMERIC_FEATURES,
    TARGET_COL,
)
from src.predict import load_model_metadata, predict_player

EXPECTED_FIGURES: tuple[str, ...] = (
    "01_cheater_rules_breakdown.png",
    "02_sampling_class_balance.png",
    "03_model_comparison_f1_auc.png",
    "04_roc_and_pr_curves.png",
    "05_confusion_matrix_threshold.png",
    "06_threshold_tradeoff.png",
    "07_feature_importance_and_ablation.png",
)

RULE_THRESHOLDED_FEATURES: set[str] = {
    "boosts",
    "damageDealt",
    "damagePerKill",
    "damageVsMatchMean",
    "distancePerKill",
    "headshotKills",
    "headshotKillsVsMatchMean",
    "headshotRate",
    "heals",
    "itemsUsed",
    "killPlaceToKills",
    "kills",
    "killsPerMin",
    "killsVsMatchMean",
    "longestKill",
    "matchDuration",
    "rideDistance",
    "roadKills",
    "swimDistance",
    "totalDistance",
    "walkDistance",
    "walkDistanceVsMatchMean",
    "walkSpeed",
    "weaponsAcquired",
}


def _assert_valid_top_contributions(contribs: object) -> None:
    """Verify TreeSHAP top_contributions contract (5 dicts with feature, impact, direction)."""
    assert isinstance(contribs, list)
    assert len(contribs) == 5
    for item in contribs:
        assert isinstance(item, dict)
        assert set(item.keys()) == {"feature", "impact", "direction"}
        assert isinstance(item["feature"], str) and len(item["feature"]) > 0
        assert isinstance(item["impact"], (int, float))
        assert np.isfinite(float(item["impact"]))
        assert item["direction"] in {"increases_risk", "decreases_risk"}


def test_processed_dataset_integrity() -> None:
    """Processed 500K parquet is pure 6-mode public matches, NaN-free, with 4 match-relative features."""
    assert PROCESSED_DATA_PATH.exists(), f"Missing dataset: {PROCESSED_DATA_PATH}"
    assert AUDIT_REPORT_PATH.exists(), f"Missing audit report: {AUDIT_REPORT_PATH}"

    audit = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8"))
    metadata = load_model_metadata()
    expected_cheaters = int(audit["sampling_summary"]["total_unique_cheaters"])
    assert expected_cheaters == int(audit["sampling_summary"]["sample_cheaters"])
    assert expected_cheaters == (
        int(metadata["dataset_split"]["train_cheaters"])
        + int(metadata["dataset_split"]["test_cheaters"])
    )
    assert int(audit["cleaning_counts"]["dropped_custom_lobby_rows"]) > 0
    assert int(audit["rule_sanity_check"]["rule_count_total"]) == 15
    assert len(audit["per_rule_flagged_counts"]) == 15
    assert "lobby_wipe_80pct" in audit["per_rule_flagged_counts"]
    assert audit["rule_sanity_check"]["dead_rules"] == []

    df = pd.read_parquet(PROCESSED_DATA_PATH)
    assert len(df) == TARGET_SAMPLE_SIZE == int(audit["sampling_summary"]["sample_rows"]) == 500_000

    # (a) Zero custom/event lobbies: strictly the 6 standard public modes
    expected_public_modes = {
        "solo",
        "solo-fpp",
        "duo",
        "duo-fpp",
        "squad",
        "squad-fpp",
    }
    assert expected_public_modes == set(STANDARD_MATCH_TYPES)
    observed_modes = set(df["matchType"].astype(str).unique().tolist())
    assert observed_modes == expected_public_modes, f"Unexpected custom/event modes: {observed_modes}"
    assert set(df["matchTypeGroup"].astype(str).unique().tolist()) == {"solo", "duo", "squad"}

    # (b) All 4 match-relative features exist in pubg_500k.parquet with 0 NaNs
    expected_match_rel = [
        "killsVsMatchMean",
        "damageVsMatchMean",
        "headshotKillsVsMatchMean",
        "walkDistanceVsMatchMean",
    ]
    assert MATCH_RELATIVE_FEATURES == expected_match_rel
    for col in expected_match_rel:
        assert col in df.columns, f"Missing match-relative column: {col}"
        assert int(df[col].isna().sum()) == 0, f"NaNs found in {col}"
        assert np.isfinite(df[col].to_numpy(dtype=np.float64)).all()

    model_cols = FULL_NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert int(df[model_cols].isna().sum().sum()) == 0
    assert np.isfinite(df[FULL_NUMERIC_FEATURES].to_numpy(dtype=np.float64)).all()
    assert int(df[TARGET_COL].sum()) == expected_cheaters


def test_strict_rules_and_model_on_pro_vs_cheater_profiles() -> None:
    """Clean pro players pass; clear aimbot/teleport/longestKill/speedhack cheaters are flagged."""
    metadata = load_model_metadata()
    tuned_threshold = float(metadata["tuned_threshold"])

    pro_player = {
        "kills": 18,
        "headshotKills": 6,
        "walkDistance": 2800.0,
        "rideDistance": 1200.0,
        "damageDealt": 1900.0,
        "longestKill": 250.0,
        "matchDuration": 1650,
        "killPlace": 1,
        "winPlacePerc": 1.0,
        "weaponsAcquired": 6,
        "heals": 4,
        "boosts": 5,
        "DBNOs": 10,
        "killStreaks": 3,
        "matchType": "squad-fpp",
    }
    pro_res = predict_player(pro_player)
    assert pro_res["triggered_rules"] == []
    assert pro_res["probability"] < tuned_threshold
    assert pro_res["is_cheater"] == 0
    assert pro_res["label"] == "Legitimate Player"
    assert pro_res["threshold"] == tuned_threshold
    assert pro_res["risk_tier"] in {"Low", "Medium", "High", "Critical"}
    for key in (
        "headshotRate",
        "totalDistance",
        "walkSpeed",
        "killsPerMin",
        "damagePerKill",
        "killsVsMatchMean",
        "damageVsMatchMean",
        "headshotKillsVsMatchMean",
        "walkDistanceVsMatchMean",
    ):
        assert key in pro_res["engineered_summary"]
    _assert_valid_top_contributions(pro_res["top_contributions"])

    cheater_cases: list[tuple[str, dict[str, int | float | str]]] = [
        (
            "aimbot_headshot",
            {
                "kills": 14,
                "headshotKills": 14,
                "walkDistance": 2500.0,
                "damageDealt": 1500.0,
                "longestKill": 180.0,
                "matchDuration": 1500,
                "killPlace": 1,
                "winPlacePerc": 0.95,
            },
        ),
        (
            "aimbot_high_kill_hs",
            {
                "kills": 16,
                "headshotKills": 14,
                "walkDistance": 2500.0,
                "damageDealt": 1800.0,
                "longestKill": 180.0,
                "matchDuration": 1500,
                "killPlace": 1,
                "winPlacePerc": 0.95,
            },
        ),
        (
            "zero_dist_kills",
            {
                "kills": 3,
                "headshotKills": 1,
                "walkDistance": 0.0,
                "rideDistance": 0.0,
                "swimDistance": 0.0,
                "damageDealt": 310.0,
                "longestKill": 45.0,
                "matchDuration": 1350,
                "killPlace": 12,
                "winPlacePerc": 0.35,
                "DBNOs": 2,
                "weaponsAcquired": 1,
                "heals": 0,
                "boosts": 0,
                "killStreaks": 2,
                "matchType": "squad-fpp",
            },
        ),
        (
            "impossible_longest_kill",
            {
                "kills": 4,
                "headshotKills": 1,
                "damageDealt": 783.9,
                "longestKill": 1150.0,
                "walkDistance": 3052.0,
                "rideDistance": 723.2,
                "matchDuration": 1864,
                "weaponsAcquired": 9,
                "heals": 1,
                "boosts": 3,
                "rankPoints": -1,
                "winPlacePerc": 0.9231,
                "matchType": "squad",
            },
        ),
        (
            "impossible_walk_speed",
            {
                "kills": 2,
                "headshotKills": 0,
                "damageDealt": 273.3,
                "longestKill": 136.8,
                "walkDistance": 16000.0,
                "rideDistance": 1575.0,
                "swimDistance": 59.05,
                "matchDuration": 1200,
                "killPlace": 11,
                "killPoints": 1300,
                "killStreaks": 1,
                "maxPlace": 97,
                "numGroups": 93,
                "rankPoints": -1,
                "weaponsAcquired": 3,
                "boosts": 3,
                "heals": 1,
                "winPoints": 1583,
                "winPlacePerc": 1.0,
                "matchType": "solo-fpp",
            },
        ),
    ]

    for expected_rule, stats in cheater_cases:
        res = predict_player(stats)
        assert expected_rule in res["triggered_rules"], (
            f"Expected rule {expected_rule!r}, got {res['triggered_rules']}"
        )
        assert res["probability"] >= tuned_threshold, (
            f"Model missed {expected_rule}: prob={res['probability']:.6f} < {tuned_threshold}"
        )
        assert res["is_cheater"] == 1
        assert res["label"] == "Cheater"
        assert res["risk_tier"] == "Critical"
        _assert_valid_top_contributions(res["top_contributions"])


def test_no_data_leakage_in_feature_lists() -> None:
    """IDs, target, and audit columns never enter feature lists; behavioral set excludes rule features."""
    forbidden = set(ID_COLS) | {TARGET_COL} | set(AUDIT_ONLY_COLS)
    metadata = load_model_metadata()

    feature_lists = [
        RAW_NUMERIC_FEATURES,
        ENGINEERED_NUMERIC_FEATURES,
        FULL_NUMERIC_FEATURES,
        BEHAVIORAL_NON_RULE_NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        metadata["full_input_features"],
        metadata["behavioral_input_features"],
    ]
    for flist in feature_lists:
        assert forbidden.isdisjoint(flist), f"Leakage columns found: {forbidden.intersection(flist)}"

    ablation = json.loads((REPORTS_DIR / "ablation_results.json").read_text(encoding="utf-8"))
    excluded_in_report = set(ablation["excluded_rule_features"])
    assert excluded_in_report == RULE_THRESHOLDED_FEATURES
    assert RULE_THRESHOLDED_FEATURES.isdisjoint(BEHAVIORAL_NON_RULE_NUMERIC_FEATURES)
    assert RULE_THRESHOLDED_FEATURES.isdisjoint(metadata["behavioral_input_features"])
    assert "killPlaceToKills" not in BEHAVIORAL_NON_RULE_NUMERIC_FEATURES
    assert "matchDuration" not in BEHAVIORAL_NON_RULE_NUMERIC_FEATURES
    assert len(BEHAVIORAL_NON_RULE_NUMERIC_FEATURES) == 13
    assert len(metadata["behavioral_input_features"]) == 14


def test_match_grouped_split_cv_selection_and_float64_parquet() -> None:
    """Verify zero matchId overlap, CV-only winner selection, and float64 test probabilities."""
    metadata = load_model_metadata()
    assert metadata["shared_match_ids_between_train_test"] == 0
    assert metadata["dataset_split"]["shared_match_ids_between_train_test"] == 0
    assert "StratifiedGroupKFold" in metadata["split_strategy"]
    assert "matchId" in metadata["split_strategy"]

    selection_criterion = str(metadata["selection_criterion"])
    assert "StratifiedGroupKFold" in selection_criterion
    assert "CV F1" in selection_criterion
    assert "reserved for final evaluation only" in selection_criterion.lower()

    from src.train_models import load_and_split_data

    df, _, train_idx, test_idx = load_and_split_data(PROCESSED_DATA_PATH)
    train_matches = set(df["matchId"].iloc[train_idx].astype(str))
    test_matches = set(df["matchId"].iloc[test_idx].astype(str))
    assert len(train_matches & test_matches) == 0

    preds_df = pd.read_parquet(REPORTS_DIR / "test_predictions.parquet")
    prob_cols = [c for c in preds_df.columns if c.startswith("prob_")]
    assert len(prob_cols) >= 8
    for col in prob_cols:
        assert preds_df[col].dtype == np.float64, f"Expected float64 for {col}, got {preds_df[col].dtype}"

    comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    assert len(comp_df) == 8
    assert "cv_f1" in comp_df.columns
    assert int(comp_df["cv_f1"].isna().sum()) == 0
    max_cv_f1 = float(comp_df["cv_f1"].max())
    winner_row = comp_df.loc[comp_df["model_name"] == metadata["winner_model_name"]].iloc[0]
    assert np.isclose(float(winner_row["cv_f1"]), max_cv_f1)


def test_rubric_artifacts_and_metrics() -> None:
    """Comparison CSV, GridSearchCV, metadata, and ablation meet all rubric and quality gates."""
    comparison_path = REPORTS_DIR / "model_comparison.csv"
    gridsearch_path = REPORTS_DIR / "gridsearch_results.json"
    ablation_path = REPORTS_DIR / "ablation_results.json"

    assert comparison_path.exists()
    assert gridsearch_path.exists()
    assert ablation_path.exists()

    comp_df = pd.read_csv(comparison_path)
    model_names = set(comp_df["model_name"].tolist())

    required_studied = {
        "DecisionTree (Entropy)",
        "DecisionTree (CART / Gini)",
        "RandomForestClassifier",
        "LogisticRegression",
        "GaussianNB",
        "BernoulliNB",
    }
    required_bonus = {
        "XGBClassifier",
        "LGBMClassifier",
    }
    removed_models = {
        "LinearSVC (Calibrated)",
        "SVC (Kernel - 20K)",
    }
    required_tuned = required_studied | required_bonus

    assert len(comp_df) == 8
    assert int((comp_df["category"] == "studied").sum()) == 6
    assert int((comp_df["category"] == "bonus").sum()) == 2
    assert set(comp_df.loc[comp_df["category"] == "studied", "model_name"]) == required_studied
    assert set(comp_df.loc[comp_df["category"] == "bonus", "model_name"]) == required_bonus
    assert model_names == required_studied | required_bonus
    assert removed_models.isdisjoint(model_names)

    gridsearch = json.loads(gridsearch_path.read_text(encoding="utf-8"))
    assert set(gridsearch["models"].keys()) == required_tuned

    metadata = load_model_metadata()
    winner_row = comp_df.loc[comp_df["model_name"] == metadata["winner_model_name"]].iloc[0]
    default_metrics = metadata["winner_test_metrics_default_threshold"]
    tuned_metrics = metadata["winner_test_metrics_tuned_threshold"]
    assert np.isclose(float(winner_row["f1"]), float(default_metrics["f1"]))
    assert tuned_metrics["roc_auc"] > 0.94
    assert tuned_metrics["pr_auc"] > 0.85
    assert tuned_metrics["precision"] >= 0.95
    assert tuned_metrics["recall"] > 0.88
    assert tuned_metrics["f1"] > 0.90
    assert tuned_metrics["fpr"] < 0.0001

    ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
    behavioral_xgb = ablation["models"]["XGBClassifier (Behavioral Ablation)"]
    assert behavioral_xgb["test_metrics_default_threshold"]["roc_auc"] > 0.87


def test_behavioral_model_inference() -> None:
    """Behavioral-only inference returns a valid probability without rule-thresholded inputs."""
    behavioral_only_stats = {
        "assists": 1,
        "DBNOs": 2,
        "killPlace": 2,
        "killPoints": 1350,
        "killStreaks": 2,
        "maxPlace": 28,
        "numGroups": 26,
        "rankPoints": 1500,
        "revives": 0,
        "teamKills": 0,
        "vehicleDestroys": 0,
        "winPoints": 1500,
        "winPlacePerc": 0.96,
        "matchTypeGroup": "squad",
    }
    res = predict_player(behavioral_only_stats, use_behavioral_only=True)
    assert 0.0 <= res["probability"] <= 1.0
    assert res["is_cheater"] in (0, 1)
    assert res["label"] in ("Cheater", "Legitimate Player")
    assert res["risk_tier"] in {"Low", "Medium", "High", "Critical"}
    assert isinstance(res["triggered_rules"], list)
    _assert_valid_top_contributions(res["top_contributions"])

    custom = predict_player(behavioral_only_stats, threshold=0.5, use_behavioral_only=True)
    assert custom["threshold"] == 0.5
    _assert_valid_top_contributions(custom["top_contributions"])


def test_figures_and_executed_notebook() -> None:
    """All 7 PNG figures are valid (> 10 KB) and the notebook is cleanly executed with 0 errors."""
    png_magic = b"\x89PNG\r\n\x1a\n"
    for filename in EXPECTED_FIGURES:
        fig_path = FIGURES_DIR / filename
        assert fig_path.exists(), f"Missing figure: {fig_path}"
        assert fig_path.stat().st_size > 10_240, f"Figure too small: {fig_path}"
        assert fig_path.read_bytes()[:8] == png_magic, f"Invalid PNG header: {fig_path}"

    nb_path: Path = PROJECT_ROOT / "notebooks" / "PUBG_Cheater_Detection.ipynb"
    assert nb_path.exists(), f"Missing notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    code_cells = [cell for cell in nb.get("cells", []) if cell.get("cell_type") == "code"]
    assert len(code_cells) > 0
    executed_cells = [cell for cell in code_cells if cell.get("execution_count") is not None]
    assert len(executed_cells) == len(code_cells)
    cells_with_outputs = [cell for cell in code_cells if cell.get("outputs")]
    assert len(cells_with_outputs) > 0

    error_outputs = [
        output
        for cell in code_cells
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]
    assert len(error_outputs) == 0, f"Notebook contains error outputs: {error_outputs}"

"""FastAPI GUI & REST endpoint tests for Pan Judgment V1."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.server import app
from src.config import AUDIT_REPORT_PATH, STANDARD_MATCH_TYPES
from src.predict import load_model_metadata

client = TestClient(app)


def _assert_api_top_contributions(contribs: object) -> None:
    """Verify POST /api/predict returns 5 TreeSHAP contribution dicts."""
    assert isinstance(contribs, list)
    assert len(contribs) == 5
    for item in contribs:
        assert isinstance(item, dict)
        assert set(item.keys()) == {"feature", "impact", "direction"}
        assert isinstance(item["feature"], str) and len(item["feature"]) > 0
        assert isinstance(item["impact"], (int, float))
        assert np.isfinite(float(item["impact"]))
        assert item["direction"] in {"increases_risk", "decreases_risk"}


def test_index_and_static_assets_served() -> None:
    """GET / returns 200 with PUBG Anti-Cheat ML console and static assets are accessible."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert "PUBG Anti-Cheat ML" in resp.text

    for asset_path in (
        "/static/styles.css",
        "/static/app.js",
    ):
        asset_resp = client.get(asset_path)
        assert asset_resp.status_code == 200, f"Failed serving {asset_path}"
        assert len(asset_resp.content) > 512


def test_api_overview_returns_8_models_and_winner() -> None:
    """GET /api/overview returns 200 with all 8 models (6 studied + 2 bonus) and 15-rule audit."""
    expected_meta = load_model_metadata()
    expected_audit = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8"))

    resp = client.get("/api/overview")
    assert resp.status_code == 200
    data = resp.json()

    assert data["winner_model_name"] == expected_meta["winner_model_name"]
    assert data["model_metadata"]["winner_model_name"] == expected_meta["winner_model_name"]
    assert data["model_metadata"]["shared_match_ids_between_train_test"] == 0
    assert set(data["model_metadata"]["standard_match_types"]) == set(STANDARD_MATCH_TYPES)
    assert len(data["model_comparison"]) == 8
    studied_names = {m["model_name"] for m in data["model_comparison"] if m["category"] == "studied"}
    bonus_names = {m["model_name"] for m in data["model_comparison"] if m["category"] == "bonus"}
    assert studied_names == {
        "DecisionTree (Entropy)",
        "DecisionTree (CART / Gini)",
        "RandomForestClassifier",
        "LogisticRegression",
        "GaussianNB",
        "BernoulliNB",
    }
    assert bonus_names == {"XGBClassifier", "LGBMClassifier"}
    assert "LinearSVC (Calibrated)" not in studied_names | bonus_names
    assert "SVC (Kernel - 20K)" not in studied_names | bonus_names
    assert "cheater_rules_audit" in data
    assert data["cheater_rules_audit"]["rule_sanity_check"]["rule_count_total"] == 15
    assert "lobby_wipe_80pct" in data["cheater_rules_audit"]["per_rule_flagged_counts"]
    assert (
        data["cheater_rules_audit"]["sampling_summary"]["total_unique_cheaters"]
        == expected_audit["sampling_summary"]["total_unique_cheaters"]
    )
    assert (
        data["cheater_rules_audit"]["cleaning_counts"]["dropped_custom_lobby_rows"]
        == expected_audit["cleaning_counts"]["dropped_custom_lobby_rows"]
    )
    assert "ablation_results" in data
    assert "gridsearch_results" in data


def test_api_predict_clean_aimbot_validation_and_behavioral() -> None:
    """POST /api/predict handles Clean Pro, Aimbot, 422 validation, and behavioral ablation."""
    clean_pro = {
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
    res_clean = client.post("/api/predict", json=clean_pro)
    assert res_clean.status_code == 200
    clean_json = res_clean.json()
    assert clean_json["is_cheater"] is False
    assert clean_json["triggered_rules"] == []
    _assert_api_top_contributions(clean_json["top_contributions"])

    aimbot = {
        "kills": 14,
        "headshotKills": 14,
        "walkDistance": 2500.0,
        "damageDealt": 1500.0,
        "longestKill": 180.0,
        "matchDuration": 1500,
        "killPlace": 1,
        "winPlacePerc": 0.95,
    }
    res_aimbot = client.post("/api/predict", json=aimbot)
    assert res_aimbot.status_code == 200
    aimbot_json = res_aimbot.json()
    assert aimbot_json["is_cheater"] is True
    assert "aimbot_headshot" in aimbot_json["triggered_rules"]
    _assert_api_top_contributions(aimbot_json["top_contributions"])

    # Invalid headshotKills > kills -> HTTP 422
    res_invalid = client.post("/api/predict", json={"kills": 5, "headshotKills": 6})
    assert res_invalid.status_code == 422

    # Behavioral-only anti-leakage pipeline -> valid probability in [0, 1] + 5 TreeSHAP contributions
    res_behav = client.post(
        "/api/predict",
        json={
            **aimbot,
            "use_behavioral_only": True,
        },
    )
    assert res_behav.status_code == 200
    behav_json = res_behav.json()
    assert 0.0 <= behav_json["probability"] <= 1.0
    assert behav_json["use_behavioral_only"] is True
    _assert_api_top_contributions(behav_json["top_contributions"])


def test_api_predict_csv_batch_upload() -> None:
    """POST /api/predict_csv processes an in-memory CSV and returns accurate counts."""
    csv_content = (
        "Id,kills,headshotKills,damageDealt,longestKill,walkDistance,rideDistance,swimDistance,matchDuration,killPlace,winPlacePerc,DBNOs,weaponsAcquired,heals,boosts,killStreaks,matchType\n"
        "CLEAN_01,18,6,1900.0,250.0,2800.0,1200.0,0.0,1650,1,1.0,10,6,4,5,3,squad-fpp\n"
        "CLEAN_02,2,0,240.0,60.0,1500.0,300.0,0.0,1400,32,0.55,1,4,2,1,1,squad-fpp\n"
        "AIMBOT_03,14,14,1500.0,180.0,2500.0,0.0,0.0,1500,1,0.95,0,5,1,2,3,squad-fpp\n"
        "TELEPORT_04,3,1,310.0,45.0,0.0,0.0,0.0,1350,12,0.35,2,1,0,0,2,squad-fpp\n"
    )
    files = {"file": ("mini_batch.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    resp = client.post("/api/predict_csv", files=files)
    assert resp.status_code == 200
    body = resp.json()

    assert body["total_rows"] == 4
    assert body["cheaters_flagged"] == 2
    assert body["legit_players"] == 2
    assert body["flag_rate_pct"] == 50.0
    assert len(body["top_rows"]) == 4
    flagged_ids = {row["Id"] for row in body["top_rows"] if row["is_cheater"]}
    assert flagged_ids == {"AIMBOT_03", "TELEPORT_04"}


def test_api_predict_rejects_non_finite_numeric_values() -> None:
    """POST /api/predict rejects NaN, inf, and -inf with HTTP 422 naming the invalid field."""
    non_finite_raw_payloads = [
        ('{"kills": Infinity, "headshotKills": 0}', "kills"),
        ('{"kills": -Infinity, "headshotKills": 0}', "kills"),
        ('{"kills": NaN, "headshotKills": 0}', "kills"),
        ('{"kills": 2, "headshotKills": 1, "damageDealt": NaN}', "damageDealt"),
        ('{"kills": 2, "headshotKills": 1, "walkDistance": Infinity}', "walkDistance"),
        ('{"kills": 2, "headshotKills": 1, "winPlacePerc": -Infinity}', "winPlacePerc"),
    ]
    for raw_json, field_name in non_finite_raw_payloads:
        resp = client.post(
            "/api/predict",
            content=raw_json.encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422, f"Expected 422 for {raw_json}, got {resp.status_code}"
        assert field_name in resp.text

    for bad_token in ("inf", "-inf", "NaN"):
        resp = client.post("/api/predict", json={"kills": bad_token, "headshotKills": 0})
        assert resp.status_code == 422
        assert "kills" in resp.text


def test_api_predict_csv_hardened_validation_and_two_row_batch() -> None:
    """POST /api/predict_csv enforces 400/413/422 contracts and scores valid 2-row CSVs."""
    # 1. Empty CSV -> HTTP 400
    resp_empty = client.post(
        "/api/predict_csv",
        files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")},
    )
    assert resp_empty.status_code == 400

    # 2. CSV with zero recognized player stat columns -> HTTP 400
    no_stat_csv = "Id,username,notes\nP1,alpha,hello\nP2,beta,world\n"
    resp_no_cols = client.post(
        "/api/predict_csv",
        files={"file": ("no_stats.csv", io.BytesIO(no_stat_csv.encode("utf-8")), "text/csv")},
    )
    assert resp_no_cols.status_code == 400
    assert "stat column" in resp_no_cols.json()["detail"].lower()

    # 3. CSV with 5,001 data rows -> HTTP 413 (no silent truncation)
    header = "kills,headshotKills,damageDealt,walkDistance,matchDuration\n"
    big_csv = header + ("1,0,100,1000,1500\n" * 5_001)
    resp_too_many = client.post(
        "/api/predict_csv",
        files={"file": ("too_big.csv", io.BytesIO(big_csv.encode("utf-8")), "text/csv")},
    )
    assert resp_too_many.status_code == 413
    assert "5,000" in resp_too_many.json()["detail"]

    # 4. headshotKills > kills in CSV -> HTTP 422 with exact 1-based row number
    bad_hs_csv = (
        "Id,kills,headshotKills,damageDealt,walkDistance,matchDuration\n"
        "OK_1,3,1,300,1500,1500\n"
        "BAD_2,4,6,500,1500,1500\n"
    )
    resp_bad_hs = client.post(
        "/api/predict_csv",
        files={"file": ("bad_hs.csv", io.BytesIO(bad_hs_csv.encode("utf-8")), "text/csv")},
    )
    assert resp_bad_hs.status_code == 422
    detail_hs = resp_bad_hs.json()["detail"]
    assert "Row 2" in detail_hs
    assert "headshotKills" in detail_hs

    # 5. inf / -inf / non-numeric / negative / matchDuration <= 0 in CSV -> HTTP 422 with row number
    invalid_row_cases = [
        ("kills,headshotKills,matchDuration\ninf,0,1500\n", "Row 1", "kills"),
        ("kills,headshotKills,matchDuration\n2,0,1500\n-inf,0,1500\n", "Row 2", "kills"),
        ("kills,headshotKills,matchDuration\nnot_a_num,0,1500\n", "Row 1", "kills"),
        ("kills,headshotKills,walkDistance,matchDuration\n2,0,-10.5,1500\n", "Row 1", "walkDistance"),
        ("kills,headshotKills,matchDuration\n2,0,0\n", "Row 1", "matchDuration"),
    ]
    for csv_text, expected_row, expected_col in invalid_row_cases:
        resp_bad = client.post(
            "/api/predict_csv",
            files={"file": ("invalid.csv", io.BytesIO(csv_text.encode("utf-8")), "text/csv")},
        )
        assert resp_bad.status_code == 422, f"Expected 422 for {csv_text!r}, got {resp_bad.status_code}"
        detail = resp_bad.json()["detail"]
        assert expected_row in detail, f"Missing {expected_row} in {detail!r}"
        assert expected_col in detail, f"Missing {expected_col} in {detail!r}"

    # 6. Valid 2-row CSV -> HTTP 200 (1 flagged, 1 clean)
    two_row_csv = (
        "Id,kills,headshotKills,damageDealt,longestKill,walkDistance,rideDistance,swimDistance,matchDuration,killPlace,winPlacePerc,DBNOs,weaponsAcquired,heals,boosts,killStreaks,matchType\n"
        "CLEAN_1,2,0,220.0,45.0,1600.0,300.0,0.0,1500,35,0.52,1,4,2,1,1,squad-fpp\n"
        "AIMBOT_2,14,14,1500.0,180.0,2500.0,0.0,0.0,1500,1,0.95,0,5,1,2,3,squad-fpp\n"
    )
    resp_ok = client.post(
        "/api/predict_csv",
        files={"file": ("two_rows.csv", io.BytesIO(two_row_csv.encode("utf-8")), "text/csv")},
    )
    assert resp_ok.status_code == 200
    body = resp_ok.json()
    assert body["total_rows"] == 2
    assert body["cheaters_flagged"] == 1
    assert body["legit_players"] == 1
    assert {r["Id"] for r in body["top_rows"] if r["is_cheater"]} == {"AIMBOT_2"}


def test_api_threshold_sweep_metrics() -> None:
    """GET /api/threshold returns exact held-out test metrics matching model_metadata.json."""
    metadata = load_model_metadata()
    split = metadata["dataset_split"]
    tuned_thr = float(metadata["tuned_threshold"])
    default_thr = float(metadata["default_threshold"])
    tuned_expected = metadata["winner_test_metrics_tuned_threshold"]
    default_expected = metadata["winner_test_metrics_default_threshold"]

    resp = client.get("/api/threshold", params={"value": tuned_thr})
    assert resp.status_code == 200
    data = resp.json()

    assert data["total_test"] == int(split["test_rows"]) == 100_000
    assert data["total_cheaters"] == int(split["test_cheaters"])
    assert data["total_legit"] == int(split["test_legitimate"])
    assert data["fp"] == int(tuned_expected["fp"])
    assert data["tp"] == int(tuned_expected["tp"])
    assert data["tn"] == int(tuned_expected["tn"])
    assert data["fn"] == int(tuned_expected["fn"])
    assert np.isclose(data["precision"], float(tuned_expected["precision"]), atol=1e-5)

    resp_default = client.get("/api/threshold", params={"value": default_thr})
    assert resp_default.status_code == 200
    assert resp_default.json()["fp"] == int(default_expected["fp"])
    assert resp_default.json()["tp"] == int(default_expected["tp"])


def test_behavioral_mode_uses_oof_tuned_threshold() -> None:
    """Behavioral-only mode must default to its OOF-tuned XGBoost threshold, not the full model's 0.50."""
    ablation = json.loads(
        (Path(__file__).resolve().parent.parent / "reports" / "ablation_results.json").read_text(
            encoding="utf-8"
        )
    )
    expected_behav_thr = float(
        ablation["models"]["XGBClassifier (Behavioral Ablation)"]["oof_f1_optimal_threshold"]
    )
    assert 0.50 < expected_behav_thr <= 0.99

    resp_single = client.post(
        "/api/predict",
        json={
            "kills": 2,
            "headshotKills": 0,
            "damageDealt": 220.0,
            "longestKill": 45.0,
            "walkDistance": 1600.0,
            "rideDistance": 300.0,
            "swimDistance": 0.0,
            "matchDuration": 1500,
            "matchType": "squad-fpp",
            "use_behavioral_only": True,
        },
    )
    assert resp_single.status_code == 200
    assert np.isclose(resp_single.json()["threshold"], expected_behav_thr, atol=1e-6)

    csv_text = "Id,kills,headshotKills,matchDuration,matchType\nP1,2,0,1500,squad-fpp\n"
    resp_csv = client.post(
        "/api/predict_csv",
        params={"use_behavioral_only": "true"},
        files={"file": ("behav.csv", io.BytesIO(csv_text.encode("utf-8")), "text/csv")},
    )
    assert resp_csv.status_code == 200
    assert np.isclose(resp_csv.json()["threshold"], expected_behav_thr, atol=1e-6)


def test_api_mystery_player_returns_real_sample() -> None:
    """GET /api/mystery_player returns an anonymized real PUBG player with valid ML verdict & SHAP."""
    resp = client.get("/api/mystery_player")
    assert resp.status_code == 200
    data = resp.json()

    assert isinstance(data["case_code"], str) and data["case_code"].startswith("CASE-")
    assert isinstance(data["ground_truth_is_cheater"], bool)
    assert isinstance(data["triggered_rules"], list)

    stats = data["stats"]
    assert isinstance(stats, dict)
    for required_key in (
        "kills",
        "headshotKills",
        "damageDealt",
        "longestKill",
        "walkDistance",
        "rideDistance",
        "weaponsAcquired",
        "heals",
        "boosts",
        "matchDuration",
        "matchType",
    ):
        assert required_key in stats
    assert stats["matchDuration"] > 0
    assert stats["headshotKills"] <= stats["kills"]

    verdict = data["model_verdict"]
    assert isinstance(verdict, dict)
    assert 0.0 <= float(verdict["probability"]) <= 1.0
    assert np.isfinite(float(verdict["probability"]))
    assert isinstance(verdict["is_cheater"], bool)
    assert isinstance(verdict["engineered_summary"], dict)
    _assert_api_top_contributions(verdict["top_contributions"])


def test_api_predict_upper_bounds_and_lobby_wipe_rule() -> None:
    """POST /api/predict enforces realistic PUBG upper bounds (422) and flags >=80% lobby wipes."""
    # Impossible kills -> HTTP 422
    res_garbage = client.post("/api/predict", json={"kills": 3464574567568657, "headshotKills": 0})
    assert res_garbage.status_code == 422
    assert "kills" in res_garbage.text

    # Other unrealistic upper bounds -> HTTP 422
    for payload, field_name in (
        ({"damageDealt": 50000}, "damageDealt"),
        ({"longestKill": 5000}, "longestKill"),
        ({"walkDistance": 50000}, "walkDistance"),
        ({"rideDistance": 90000}, "rideDistance"),
        ({"swimDistance": 20000}, "swimDistance"),
        ({"weaponsAcquired": 500}, "weaponsAcquired"),
        ({"heals": 200}, "heals"),
        ({"boosts": 200}, "boosts"),
        ({"roadKills": 150}, "roadKills"),
        ({"matchDuration": 30}, "matchDuration"),
        ({"matchDuration": 7200}, "matchDuration"),
    ):
        resp_bad = client.post("/api/predict", json=payload)
        assert resp_bad.status_code == 422, f"Expected 422 for {payload}, got {resp_bad.status_code}"
        assert field_name in resp_bad.text

    # Killing >= 80% of estimated lobby triggers lobby_wipe_80pct and flags as cheater
    res_wipe = client.post(
        "/api/predict",
        json={
            "kills": 85,
            "headshotKills": 20,
            "numGroups": 25,
            "matchType": "squad-fpp",
            "damageDealt": 8500.0,
            "walkDistance": 2500.0,
            "matchDuration": 1500,
        },
    )
    assert res_wipe.status_code == 200
    wipe_json = res_wipe.json()
    assert "lobby_wipe_80pct" in wipe_json["triggered_rules"]
    assert wipe_json["is_cheater"] == 1
    assert wipe_json["is_cheater"] is True

    # Small solo lobby wipe (12 kills in 15-player solo lobby = 80%) also triggers lobby_wipe_80pct
    res_solo_wipe = client.post(
        "/api/predict",
        json={
            "kills": 12,
            "headshotKills": 2,
            "numGroups": 15,
            "matchType": "solo-fpp",
            "damageDealt": 1200.0,
            "walkDistance": 2200.0,
            "matchDuration": 1400,
        },
    )
    assert res_solo_wipe.status_code == 200
    solo_json = res_solo_wipe.json()
    assert "lobby_wipe_80pct" in solo_json["triggered_rules"]
    assert solo_json["is_cheater"] == 1



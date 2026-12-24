"""FastAPI backend for Pan Judgment V1 (PUBG Cheater Detection ML GUI)."""

from __future__ import annotations

import io
import json
import math
import random
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from src.config import AUDIT_REPORT_PATH, CHEATER_RULES, PROCESSED_DATA_PATH, REPORTS_DIR
from src.data_prep import apply_cheater_rules
from src.features import (
    BEHAVIORAL_NON_RULE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FULL_NUMERIC_FEATURES,
    add_engineered_features,
)
from src.predict import (
    DEFAULT_PLAYER_STATS,
    _classify_risk_tier,
    get_default_threshold,
    load_model,
    load_model_metadata,
    predict_player,
)

APP_DIR: Path = Path(__file__).resolve().parent
STATIC_DIR: Path = APP_DIR / "static"
INDEX_HTML_PATH: Path = STATIC_DIR / "index.html"

MODEL_COMPARISON_PATH: Path = REPORTS_DIR / "model_comparison.csv"
ABLATION_RESULTS_PATH: Path = REPORTS_DIR / "ablation_results.json"
GRIDSEARCH_RESULTS_PATH: Path = REPORTS_DIR / "gridsearch_results.json"
TEST_PREDICTIONS_PATH: Path = REPORTS_DIR / "test_predictions.parquet"
MAX_CSV_ROWS: int = 5_000
TOP_RISK_LIMIT: int = 50

PREDICT_NUMERIC_FIELDS: tuple[str, ...] = (
    "kills",
    "headshotKills",
    "damageDealt",
    "longestKill",
    "walkDistance",
    "rideDistance",
    "swimDistance",
    "matchDuration",
    "heals",
    "boosts",
    "weaponsAcquired",
    "assists",
    "DBNOs",
    "killPlace",
    "killPoints",
    "killStreaks",
    "maxPlace",
    "numGroups",
    "rankPoints",
    "revives",
    "roadKills",
    "teamKills",
    "vehicleDestroys",
    "winPoints",
    "winPlacePerc",
    "killPlaceToKills",
    "killsVsMatchMean",
    "damageVsMatchMean",
    "headshotKillsVsMatchMean",
    "walkDistanceVsMatchMean",
    "threshold",
)

NON_FINITE_TOKENS: frozenset[str] = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)
RECOGNIZED_CSV_STAT_COLUMNS: frozenset[str] = frozenset(DEFAULT_PLAYER_STATS.keys()) | {
    "matchTypeGroup"
}
CSV_NON_NEGATIVE_COLUMNS: frozenset[str] = frozenset(
    {
        "assists",
        "boosts",
        "damageDealt",
        "DBNOs",
        "headshotKills",
        "heals",
        "killPoints",
        "kills",
        "killStreaks",
        "longestKill",
        "revives",
        "rideDistance",
        "roadKills",
        "swimDistance",
        "teamKills",
        "vehicleDestroys",
        "walkDistance",
        "weaponsAcquired",
        "winPoints",
        "winPlacePerc",
        "killPlaceToKills",
    }
)
CSV_MIN_ONE_COLUMNS: frozenset[str] = frozenset({"killPlace", "maxPlace", "numGroups"})
CSV_OPTIONAL_FLOAT_COLUMNS: tuple[str, ...] = (
    "killPlaceToKills",
    "killsVsMatchMean",
    "damageVsMatchMean",
    "headshotKillsVsMatchMean",
    "walkDistanceVsMatchMean",
)

app = FastAPI(
    title="Pan Judgment V1 — PUBG Rule-Anomaly Review System",
    description="Scan. Detect. Review. Real-time ML anomaly triage & evaluation suite (flags for human review, never auto-bans).",
    version="1.1.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _sanitize_validation_obj(obj: Any) -> Any:
    """Make Pydantic validation errors strictly JSON-compliant (convert NaN/inf/-inf to strings)."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_validation_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_validation_obj(v) for v in obj]
    if isinstance(obj, BaseException):
        return str(obj)
    return obj


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return JSON-compliant HTTP 422 even when rejected request inputs contain NaN/inf/-inf."""
    return JSONResponse(
        status_code=422,
        content={"detail": _sanitize_validation_obj(exc.errors())},
    )


class PredictRequest(BaseModel):
    """Strict input contract for single-player PUBG telemetry inference."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    kills: int = Field(default=0, ge=0, le=99)
    headshotKills: int = Field(default=0, ge=0, le=99)
    damageDealt: float = Field(default=100.0, ge=0.0, le=15000.0)
    longestKill: float = Field(default=0.0, ge=0.0, le=2000.0)
    walkDistance: float = Field(default=1000.0, ge=0.0, le=30000.0)
    rideDistance: float = Field(default=0.0, ge=0.0, le=60000.0)
    swimDistance: float = Field(default=0.0, ge=0.0, le=10000.0)
    matchDuration: int = Field(default=1500, ge=60, le=3600)
    heals: int = Field(default=1, ge=0, le=100)
    boosts: int = Field(default=1, ge=0, le=100)
    weaponsAcquired: int = Field(default=4, ge=0, le=200)
    assists: int = Field(default=0, ge=0)
    DBNOs: int = Field(default=0, ge=0)
    killPlace: int = Field(default=50, ge=1)
    killPoints: int = Field(default=0, ge=0)
    killStreaks: int = Field(default=0, ge=0)
    maxPlace: int = Field(default=28, ge=1)
    numGroups: int = Field(default=27, ge=1)
    rankPoints: int = Field(default=1500, ge=-1)
    revives: int = Field(default=0, ge=0)
    roadKills: int = Field(default=0, ge=0, le=99)
    teamKills: int = Field(default=0, ge=0)
    vehicleDestroys: int = Field(default=0, ge=0)
    winPoints: int = Field(default=0, ge=0)
    winPlacePerc: float = Field(default=0.5, ge=0.0, le=1.0)
    matchType: str | None = Field(default=None)
    matchTypeGroup: str | None = Field(default=None)
    killPlaceToKills: float | None = Field(default=None, ge=0.0)
    killsVsMatchMean: float | None = Field(default=None)
    damageVsMatchMean: float | None = Field(default=None)
    headshotKillsVsMatchMean: float | None = Field(default=None)
    walkDistanceVsMatchMean: float | None = Field(default=None)

    threshold: float | None = Field(default=None, ge=0.01, le=0.99)
    use_behavioral_only: bool = Field(default=False)

    @field_validator(*PREDICT_NUMERIC_FIELDS, mode="before")
    @classmethod
    def reject_non_finite_numeric(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None or isinstance(value, bool):
            return value
        field_name = info.field_name or "numeric_field"
        if isinstance(value, (int, float)):
            if not math.isfinite(float(value)):
                raise ValueError(
                    f"Field '{field_name}' must be a finite number (NaN, inf, and -inf are not allowed)."
                )
            return value
        if isinstance(value, str):
            stripped = value.strip().lower()
            if stripped in NON_FINITE_TOKENS:
                raise ValueError(
                    f"Field '{field_name}' must be a finite number (NaN, inf, and -inf are not allowed)."
                )
            try:
                parsed = float(stripped)
            except ValueError:
                return value
            if not math.isfinite(parsed):
                raise ValueError(
                    f"Field '{field_name}' must be a finite number (NaN, inf, and -inf are not allowed)."
                )
        return value

    @model_validator(mode="after")
    def validate_headshots_not_exceeding_kills(self) -> PredictRequest:
        if self.headshotKills > self.kills:
            raise ValueError(
                f"headshotKills ({self.headshotKills}) cannot exceed kills ({self.kills})."
            )
        return self


@lru_cache(maxsize=1)
def _load_overview_payload() -> dict[str, Any]:
    """Load and cache all pipeline reports and model comparison metrics."""
    metadata = load_model_metadata()
    audit = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8"))
    ablation = json.loads(ABLATION_RESULTS_PATH.read_text(encoding="utf-8"))
    gridsearch = json.loads(GRIDSEARCH_RESULTS_PATH.read_text(encoding="utf-8"))
    comparison_df = pd.read_csv(MODEL_COMPARISON_PATH)
    model_comparison = comparison_df.to_dict(orient="records")

    return {
        "winner_model_name": metadata["winner_model_name"],
        "model_metadata": metadata,
        "cheater_rules_audit": audit,
        "ablation_results": ablation,
        "gridsearch_results": gridsearch,
        "model_comparison": model_comparison,
    }


MYSTERY_INT_FIELDS: frozenset[str] = frozenset(
    {
        "assists",
        "boosts",
        "DBNOs",
        "headshotKills",
        "heals",
        "killPlace",
        "killPoints",
        "kills",
        "killStreaks",
        "matchDuration",
        "maxPlace",
        "numGroups",
        "rankPoints",
        "revives",
        "roadKills",
        "teamKills",
        "vehicleDestroys",
        "weaponsAcquired",
        "winPoints",
    }
)
MYSTERY_FLOAT_FIELDS: frozenset[str] = frozenset(
    {
        "damageDealt",
        "longestKill",
        "rideDistance",
        "swimDistance",
        "walkDistance",
        "winPlacePerc",
    }
)
MYSTERY_STAT_COLUMNS: tuple[str, ...] = tuple(DEFAULT_PLAYER_STATS.keys())
MYSTERY_PARQUET_COLUMNS: list[str] = [*MYSTERY_STAT_COLUMNS, "is_cheater", "triggered_rules"]


@lru_cache(maxsize=1)
def _load_cached_test_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Cache the 100,000 held-out test ground-truth labels and winner probabilities."""
    metadata = load_model_metadata()
    winner_name = str(metadata["winner_model_name"])
    pred_cols = metadata.get("test_prediction_columns") or {}
    winner_col = pred_cols.get(winner_name)
    if not winner_col:
        slug = re.sub(r"[^a-z0-9]+", "_", winner_name.lower()).strip("_")
        winner_col = f"prob_{slug}"
    df = pd.read_parquet(TEST_PREDICTIONS_PATH, columns=["y_true", winner_col])
    y_true = df["y_true"].to_numpy(dtype=np.int8, copy=True)
    y_prob = df[winner_col].to_numpy(dtype=np.float64, copy=True)
    return y_true, y_prob


def _row_to_mystery_entry(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a parquet row dict into a strictly finite, anonymized mystery player entry."""
    stats: dict[str, int | float | str] = {}
    for col in MYSTERY_STAT_COLUMNS:
        raw_val = row.get(col)
        if col == "matchType":
            mt = str(raw_val).strip() if raw_val is not None else ""
            stats[col] = mt or str(DEFAULT_PLAYER_STATS[col])
        elif col in MYSTERY_INT_FIELDS:
            num = float(raw_val) if raw_val is not None and pd.notna(raw_val) else float(DEFAULT_PLAYER_STATS[col])
            stats[col] = int(round(num)) if math.isfinite(num) else int(DEFAULT_PLAYER_STATS[col])
        else:
            num = float(raw_val) if raw_val is not None and pd.notna(raw_val) else float(DEFAULT_PLAYER_STATS[col])
            if not math.isfinite(num):
                num = float(DEFAULT_PLAYER_STATS[col])
            decimals = 4 if col == "winPlacePerc" else 2
            stats[col] = round(num, decimals)

    # Guarantee schema invariants even on noisy rows
    if int(stats["matchDuration"]) <= 0:
        stats["matchDuration"] = 1
    if int(stats["headshotKills"]) > int(stats["kills"]):
        stats["headshotKills"] = int(stats["kills"])

    raw_rules = row.get("triggered_rules")
    rules_str = "" if raw_rules is None or (isinstance(raw_rules, float) and math.isnan(raw_rules)) else str(raw_rules)
    triggered_rules = [r.strip() for r in rules_str.split(",") if r.strip()]

    return {
        "stats": stats,
        "ground_truth_is_cheater": bool(int(row["is_cheater"]) == 1),
        "triggered_rules": triggered_rules,
    }


@lru_cache(maxsize=1)
def _load_mystery_pool() -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Load and cache a balanced pool of real anonymized PUBG players for Beat the Model."""
    df = pd.read_parquet(PROCESSED_DATA_PATH, columns=MYSTERY_PARQUET_COLUMNS)
    valid_mask = (df["matchDuration"] > 0) & (df["headshotKills"] <= df["kills"])
    df = df.loc[valid_mask]

    cheaters_df = df.loc[df["is_cheater"] == 1]
    legit_high_df = df.loc[(df["is_cheater"] == 0) & (df["kills"] >= 8)]
    legit_norm_df = df.loc[(df["is_cheater"] == 0) & (df["kills"] < 8)]

    cheater_sample = cheaters_df.sample(n=min(250, len(cheaters_df)), random_state=42)
    legit_high_sample = legit_high_df.sample(n=min(150, len(legit_high_df)), random_state=42)
    legit_norm_sample = legit_norm_df.sample(n=min(100, len(legit_norm_df)), random_state=42)
    legit_sample = pd.concat([legit_high_sample, legit_norm_sample], ignore_index=True)

    cheater_pool = tuple(_row_to_mystery_entry(r) for r in cheater_sample.to_dict(orient="records"))
    legit_pool = tuple(_row_to_mystery_entry(r) for r in legit_sample.to_dict(orient="records"))
    return cheater_pool, legit_pool


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the Pan Judgment V1 single-page interface."""
    return FileResponse(INDEX_HTML_PATH)


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    """Return full model metadata, rule audit, ablation, GridSearchCV, and 8-model comparison."""
    return _load_overview_payload()


@app.post("/api/predict")
def post_predict(payload: PredictRequest) -> dict[str, Any]:
    """Run real ML inference (Full CV-Winner or Anti-Leakage Behavioral) on single player stats."""
    raw_dict = payload.model_dump(
        exclude={"threshold", "use_behavioral_only"},
        exclude_none=True,
    )
    # Preserve omitted kills when explicit killPlaceToKills is sent for behavioral-only calls.
    if (
        payload.use_behavioral_only
        and "killPlaceToKills" in payload.model_fields_set
        and "kills" not in payload.model_fields_set
    ):
        raw_dict.pop("kills", None)

    result = predict_player(
        raw_dict,
        threshold=payload.threshold,
        use_behavioral_only=payload.use_behavioral_only,
    )
    metadata = load_model_metadata()
    model_used = (
        str(metadata.get("behavioral_model_name", "XGBClassifier (Behavioral Ablation)"))
        if payload.use_behavioral_only
        else str(metadata["winner_model_name"])
    )
    return {
        "probability": result["probability"],
        "score_100": round(float(result["probability"]) * 100.0, 2),
        "threshold": result["threshold"],
        "is_cheater": bool(result["is_cheater"]),
        "label": result["label"],
        "risk_tier": result["risk_tier"],
        "triggered_rules": result["triggered_rules"],
        "engineered_summary": result["engineered_summary"],
        "top_contributions": result["top_contributions"],
        "use_behavioral_only": payload.use_behavioral_only,
        "model_name": model_used,
    }


def _parse_and_validate_csv_numeric_column(
    raw_series: pd.Series,
    col: str,
    default_val: float | None,
) -> np.ndarray:
    """Strictly parse a CSV numeric column, rejecting non-numeric strings, NaN/inf/-inf, and invalid bounds."""
    stripped = raw_series.astype(str).str.strip()
    is_blank = stripped == ""

    non_blank_tokens = stripped.where(~is_blank, other=np.nan)
    parsed = pd.to_numeric(non_blank_tokens, errors="coerce")

    bad_parse_mask = (~is_blank) & parsed.isna()
    if bad_parse_mask.any():
        bad_pos = int(np.flatnonzero(bad_parse_mask.to_numpy())[0])
        bad_raw = str(stripped.iloc[bad_pos])
        kind = "non-finite value" if bad_raw.lower() in NON_FINITE_TOKENS else "non-numeric value"
        raise HTTPException(
            status_code=422,
            detail=f"Row {bad_pos + 1}: invalid {kind} {bad_raw!r} in column '{col}'.",
        )

    if default_val is None:
        arr = parsed.to_numpy(dtype=np.float64)
        non_finite_mask = (~is_blank.to_numpy()) & (~np.isfinite(arr))
    else:
        arr = parsed.fillna(float(default_val)).to_numpy(dtype=np.float64)
        non_finite_mask = ~np.isfinite(arr)

    if non_finite_mask.any():
        bad_pos = int(np.flatnonzero(non_finite_mask)[0])
        bad_raw = str(stripped.iloc[bad_pos])
        raise HTTPException(
            status_code=422,
            detail=f"Row {bad_pos + 1}: non-finite value ({bad_raw!r}) is not allowed in column '{col}'.",
        )

    finite_mask = np.isfinite(arr)
    if col == "matchDuration":
        bad_dur = finite_mask & (arr <= 0.0)
        if bad_dur.any():
            bad_pos = int(np.flatnonzero(bad_dur)[0])
            raise HTTPException(
                status_code=422,
                detail=f"Row {bad_pos + 1}: matchDuration ({arr[bad_pos]:g}) must be greater than 0.",
            )
    elif col in CSV_NON_NEGATIVE_COLUMNS:
        bad_neg = finite_mask & (arr < 0.0)
        if bad_neg.any():
            bad_pos = int(np.flatnonzero(bad_neg)[0])
            raise HTTPException(
                status_code=422,
                detail=f"Row {bad_pos + 1}: column '{col}' cannot be negative (got {arr[bad_pos]:g}).",
            )
        if col == "winPlacePerc":
            bad_high = finite_mask & (arr > 1.0)
            if bad_high.any():
                bad_pos = int(np.flatnonzero(bad_high)[0])
                raise HTTPException(
                    status_code=422,
                    detail=f"Row {bad_pos + 1}: winPlacePerc ({arr[bad_pos]:g}) must be between 0.0 and 1.0.",
                )
    elif col in CSV_MIN_ONE_COLUMNS:
        bad_min1 = finite_mask & (arr < 1.0)
        if bad_min1.any():
            bad_pos = int(np.flatnonzero(bad_min1)[0])
            raise HTTPException(
                status_code=422,
                detail=f"Row {bad_pos + 1}: column '{col}' must be >= 1 (got {arr[bad_pos]:g}).",
            )
    elif col == "rankPoints":
        bad_rp = finite_mask & (arr < -1.0)
        if bad_rp.any():
            bad_pos = int(np.flatnonzero(bad_rp)[0])
            raise HTTPException(
                status_code=422,
                detail=f"Row {bad_pos + 1}: rankPoints ({arr[bad_pos]:g}) must be >= -1.",
            )

    return arr


@app.post("/api/predict_csv")
async def post_predict_csv(
    file: UploadFile = File(...),
    threshold: float | None = Query(default=None, ge=0.01, le=0.99),
    use_behavioral_only: bool = Query(default=False),
) -> dict[str, Any]:
    """Run vectorized batch inference on up to 5,000 uploaded CSV rows with strict row validation."""
    if threshold is not None and not math.isfinite(float(threshold)):
        raise HTTPException(
            status_code=422,
            detail="Query parameter 'threshold' must be a finite number between 0.01 and 0.99.",
        )

    raw_bytes = await file.read()
    if not raw_bytes or not raw_bytes.strip():
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        df_raw = pd.read_csv(
            io.BytesIO(raw_bytes),
            nrows=MAX_CSV_ROWS + 1,
            keep_default_na=False,
            dtype=str,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    if df_raw.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains 0 data rows.")

    recognized_cols = set(df_raw.columns) & RECOGNIZED_CSV_STAT_COLUMNS
    if not recognized_cols:
        raise HTTPException(
            status_code=400,
            detail=(
                "Uploaded CSV contains zero recognized PUBG player stat columns. "
                "At least one player stat column (e.g., kills, headshotKills, damageDealt, "
                "longestKill, walkDistance, matchDuration, matchType) is required."
            ),
        )

    if len(df_raw) > MAX_CSV_ROWS:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Uploaded CSV exceeds the maximum limit of {MAX_CSV_ROWS:,} data rows. "
                f"Please split the upload into files of at most {MAX_CSV_ROWS:,} rows."
            ),
        )

    df = pd.DataFrame(index=df_raw.index)
    if "Id" not in df_raw.columns:
        df["Id"] = [f"CSV-{i + 1:04d}" for i in range(len(df_raw))]
    else:
        raw_ids = df_raw["Id"].astype(str).str.strip()
        fallback_ids = pd.Series([f"CSV-{i + 1:04d}" for i in range(len(df_raw))], index=df_raw.index)
        df["Id"] = raw_ids.where(raw_ids != "", other=fallback_ids)

    for col, default_val in DEFAULT_PLAYER_STATS.items():
        if col == "matchType":
            if "matchType" not in df_raw.columns:
                if "matchTypeGroup" in df_raw.columns:
                    grp = df_raw["matchTypeGroup"].astype(str).str.strip()
                    df["matchType"] = grp.where(grp != "", other=str(default_val))
                else:
                    df["matchType"] = str(default_val)
            else:
                mt = df_raw["matchType"].astype(str).str.strip()
                df["matchType"] = mt.where(mt != "", other=str(default_val))
        else:
            if col not in df_raw.columns:
                df[col] = float(default_val)
            else:
                df[col] = _parse_and_validate_csv_numeric_column(df_raw[col], col, float(default_val))

    for opt_col in CSV_OPTIONAL_FLOAT_COLUMNS:
        if opt_col in df_raw.columns:
            df[opt_col] = _parse_and_validate_csv_numeric_column(df_raw[opt_col], opt_col, None)

    bad_hs_mask = df["headshotKills"].to_numpy(dtype=np.float64) > df["kills"].to_numpy(dtype=np.float64)
    if bad_hs_mask.any():
        bad_pos = int(np.flatnonzero(bad_hs_mask)[0])
        hs_val = float(df["headshotKills"].iloc[bad_pos])
        k_val = float(df["kills"].iloc[bad_pos])
        raise HTTPException(
            status_code=422,
            detail=f"Row {bad_pos + 1}: headshotKills ({hs_val:g}) cannot exceed kills ({k_val:g}).",
        )

    metadata = load_model_metadata()
    df = add_engineered_features(
        df,
        copy=False,
        baseline_means=metadata.get("global_match_means"),
    )
    df_audit, _ = apply_cheater_rules(df, CHEATER_RULES, copy=True)

    effective_threshold = (
        get_default_threshold(use_behavioral_only=use_behavioral_only)
        if threshold is None
        else float(threshold)
    )
    feature_cols = (
        BEHAVIORAL_NON_RULE_NUMERIC_FEATURES + CATEGORICAL_FEATURES
        if use_behavioral_only
        else FULL_NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )
    model = load_model(use_behavioral_only=use_behavioral_only)
    probs = np.clip(model.predict_proba(df[feature_cols])[:, 1], 0.0, 1.0)
    if not use_behavioral_only:
        has_rule_flag = df_audit["rule_count"].to_numpy(dtype=np.int8) > 0
        probs = np.where(has_rule_flag, np.maximum(probs, 1.0), probs)
    flags = probs >= effective_threshold

    total_rows = int(len(df))
    cheaters_flagged = int(np.sum(flags))
    legit_players = int(total_rows - cheaters_flagged)
    flag_rate_pct = round((cheaters_flagged / total_rows) * 100.0, 4)

    top_indices = np.argsort(-probs)[:TOP_RISK_LIMIT]
    top_rows: list[dict[str, Any]] = []
    for idx_np in top_indices:
        idx = int(idx_np)
        prob = float(probs[idx])
        flagged = bool(flags[idx])
        raw_rules = str(df_audit["triggered_rules"].iloc[idx] or "")
        rules_list = [r for r in raw_rules.split(",") if r]
        top_rows.append(
            {
                "row_index": idx + 1,
                "Id": str(df["Id"].iloc[idx]),
                "probability": round(prob, 6),
                "score_100": round(prob * 100.0, 2),
                "is_cheater": flagged,
                "label": "Cheater" if flagged else "Legitimate Player",
                "risk_tier": _classify_risk_tier(prob, effective_threshold),
                "kills": int(round(float(df["kills"].iloc[idx]))),
                "headshotKills": int(round(float(df["headshotKills"].iloc[idx]))),
                "headshotRate": round(float(df["headshotRate"].iloc[idx]), 4),
                "damageDealt": round(float(df["damageDealt"].iloc[idx]), 1),
                "longestKill": round(float(df["longestKill"].iloc[idx]), 1),
                "totalDistance": round(float(df["totalDistance"].iloc[idx]), 1),
                "walkSpeed": round(float(df["walkSpeed"].iloc[idx]), 3),
                "matchDuration": int(round(float(df["matchDuration"].iloc[idx]))),
                "matchType": str(df["matchType"].iloc[idx]),
                "triggered_rules": rules_list,
            }
        )

    return {
        "filename": file.filename or "uploaded.csv",
        "total_rows": total_rows,
        "cheaters_flagged": cheaters_flagged,
        "legit_players": legit_players,
        "flag_rate_pct": flag_rate_pct,
        "threshold": effective_threshold,
        "use_behavioral_only": use_behavioral_only,
        "top_rows": top_rows,
    }


@app.get("/api/mystery_player")
def get_mystery_player() -> dict[str, Any]:
    """Return one random real anonymized player (50% rule-flagged, 50% legitimate) with ML verdict."""
    cheater_pool, legit_pool = _load_mystery_pool()
    if not cheater_pool and not legit_pool:
        raise HTTPException(status_code=503, detail="Mystery player pool is unavailable.")

    pick_cheater = bool(cheater_pool) and (not legit_pool or random.random() < 0.5)
    entry = random.choice(cheater_pool if pick_cheater else legit_pool)
    stats = dict(entry["stats"])

    verdict = predict_player(stats)
    metadata = load_model_metadata()
    prob = float(verdict["probability"])
    if not math.isfinite(prob):
        prob = 0.0

    return {
        "case_code": f"CASE-{random.randint(1000, 9999)}",
        "stats": stats,
        "ground_truth_is_cheater": bool(entry["ground_truth_is_cheater"]),
        "triggered_rules": list(entry["triggered_rules"]),
        "model_verdict": {
            "probability": round(prob, 6),
            "score_100": round(prob * 100.0, 2),
            "threshold": round(float(verdict["threshold"]), 6),
            "is_cheater": bool(verdict["is_cheater"]),
            "label": str(verdict["label"]),
            "risk_tier": str(verdict["risk_tier"]),
            "triggered_rules": list(verdict["triggered_rules"]),
            "engineered_summary": dict(verdict["engineered_summary"]),
            "top_contributions": list(verdict["top_contributions"]),
            "model_name": str(metadata["winner_model_name"]),
        },
    }


@app.get("/api/threshold")
def get_threshold_metrics(
    value: float = Query(default=0.50, description="Classification probability cutoff"),
) -> dict[str, Any]:
    """Compute exact confusion matrix & metrics on the 100,000-row test set at threshold `value`."""
    if not math.isfinite(float(value)):
        raise HTTPException(
            status_code=422,
            detail="Query parameter 'value' must be a finite number.",
        )
    clamped = round(min(max(float(value), 0.01), 0.99), 4)
    y_true, y_prob = _load_cached_test_predictions()

    preds = y_prob >= clamped
    pos = y_true == 1
    neg = ~pos

    tp = int(np.sum(preds & pos))
    fp = int(np.sum(preds & neg))
    tn = int(np.sum((~preds) & neg))
    fn = int(np.sum((~preds) & pos))

    total_test = int(len(y_true))
    total_cheaters = int(np.sum(pos))
    total_legit = total_test - total_cheaters

    accuracy = (tp + tn) / total_test if total_test > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / total_legit if total_legit > 0 else 0.0

    return {
        "threshold": clamped,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "fpr": round(fpr, 8),
        "total_test": total_test,
        "total_cheaters": total_cheaters,
        "total_legit": total_legit,
    }

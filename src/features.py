"""Feature engineering, feature schemas, and leak-free preprocessing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DEFAULT_GLOBAL_MATCH_MEANS, MATCH_RELATIVE_SPECS

ID_COLS: list[str] = ["Id", "groupId", "matchId"]
TARGET_COL: str = "is_cheater"
AUDIT_ONLY_COLS: list[str] = ["triggered_rules", "rule_count"]
CATEGORICAL_FEATURES: list[str] = ["matchTypeGroup"]

RAW_NUMERIC_FEATURES: list[str] = [
    "assists",
    "boosts",
    "damageDealt",
    "DBNOs",
    "headshotKills",
    "heals",
    "killPlace",
    "killPoints",
    "kills",
    "killStreaks",
    "longestKill",
    "matchDuration",
    "maxPlace",
    "numGroups",
    "rankPoints",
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
]

MATCH_RELATIVE_FEATURES: list[str] = [rel_col for _, rel_col in MATCH_RELATIVE_SPECS]

ENGINEERED_NUMERIC_FEATURES: list[str] = [
    "totalDistance",
    "headshotRate",
    "killsPerMin",
    "walkSpeed",
    "damagePerKill",
    "itemsUsed",
    "distancePerKill",
    "killPlaceToKills",
    *MATCH_RELATIVE_FEATURES,
]

FULL_NUMERIC_FEATURES: list[str] = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

# Anti-leakage ablation set: excludes all raw/derived features directly thresholded by CHEATER_RULES,
# plus indirect reconstructors (`killPlaceToKills` recovers `kills`, `matchDuration` is `walkSpeed` denominator).
BEHAVIORAL_NON_RULE_NUMERIC_FEATURES: list[str] = [
    "assists",
    "DBNOs",
    "killPlace",
    "killPoints",
    "killStreaks",
    "maxPlace",
    "numGroups",
    "rankPoints",
    "revives",
    "teamKills",
    "vehicleDestroys",
    "winPoints",
    "winPlacePerc",
]

MATCH_TYPE_GROUP_MAP: dict[str, str] = {
    "solo": "solo",
    "solo-fpp": "solo",
    "normal-solo": "solo",
    "normal-solo-fpp": "solo",
    "duo": "duo",
    "duo-fpp": "duo",
    "normal-duo": "duo",
    "normal-duo-fpp": "duo",
    "squad": "squad",
    "squad-fpp": "squad",
    "normal-squad": "squad",
    "normal-squad-fpp": "squad",
    "crashfpp": "event",
    "crashtpp": "event",
    "flarefpp": "event",
    "flaretpp": "event",
}


def map_match_type_group(series: pd.Series) -> pd.Series:
    """Map the 16 PUBG matchType strings into solo, duo, squad, or event."""
    return series.astype(str).map(MATCH_TYPE_GROUP_MAP).fillna("event")


def _safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num_f = np.asarray(num, dtype=np.float64)
    den_f = np.asarray(den, dtype=np.float64)
    out = np.zeros(len(num_f), dtype=np.float64)
    return np.divide(num_f, den_f, out=out, where=den_f > 0)


def add_engineered_features(
    df: pd.DataFrame,
    *,
    copy: bool = True,
    baseline_means: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Add leak-free engineered gameplay & match-relative features with safe division."""
    out = df.copy() if copy else df

    walk = out["walkDistance"].to_numpy(dtype=np.float64)
    ride = out["rideDistance"].to_numpy(dtype=np.float64)
    swim = out["swimDistance"].to_numpy(dtype=np.float64)
    total_distance = walk + ride + swim

    kills = out["kills"].to_numpy(dtype=np.float64)
    duration = out["matchDuration"].to_numpy(dtype=np.float64)

    out["totalDistance"] = total_distance
    out["headshotRate"] = _safe_divide(out["headshotKills"].to_numpy(), kills)
    out["killsPerMin"] = _safe_divide(kills, duration / 60.0)
    out["walkSpeed"] = _safe_divide(walk, duration)
    out["damagePerKill"] = _safe_divide(out["damageDealt"].to_numpy(), kills)
    out["itemsUsed"] = (out["heals"] + out["boosts"]).astype(np.int32)
    out["distancePerKill"] = _safe_divide(total_distance, kills)
    out["killPlaceToKills"] = _safe_divide(out["killPlace"].to_numpy(), kills + 1.0)
    out["matchTypeGroup"] = map_match_type_group(out["matchType"])

    means = DEFAULT_GLOBAL_MATCH_MEANS if baseline_means is None else baseline_means
    for src_col, rel_col in MATCH_RELATIVE_SPECS:
        if rel_col not in out.columns:
            out[rel_col] = out[src_col].to_numpy(dtype=np.float64) - float(means[src_col])
        elif out[rel_col].isna().any():
            fallback = out[src_col].to_numpy(dtype=np.float64) - float(means[src_col])
            out[rel_col] = out[rel_col].astype(np.float64).fillna(
                pd.Series(fallback, index=out.index)
            )

    return out


def build_preprocessor(
    numeric_cols: Sequence[str] = FULL_NUMERIC_FEATURES,
    categorical_cols: Sequence[str] = CATEGORICAL_FEATURES,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a leak-free scikit-learn ColumnTransformer for tabular PUBG features."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, object, list[str]]] = [
        ("num", Pipeline(num_steps), list(numeric_cols)),
    ]

    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, list(categorical_cols)))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

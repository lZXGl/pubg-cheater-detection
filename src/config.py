from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "train_V2.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "pubg_500k.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
AUDIT_REPORT_PATH = REPORTS_DIR / "cheater_rules_audit.json"

RANDOM_STATE = 42
TARGET_SAMPLE_SIZE = 500_000
TEST_SIZE = 0.20

STANDARD_MATCH_TYPES: tuple[str, ...] = (
    "solo",
    "solo-fpp",
    "duo",
    "duo-fpp",
    "squad",
    "squad-fpp",
)

MATCH_RELATIVE_SPECS: tuple[tuple[str, str], ...] = (
    ("kills", "killsVsMatchMean"),
    ("damageDealt", "damageVsMatchMean"),
    ("headshotKills", "headshotKillsVsMatchMean"),
    ("walkDistance", "walkDistanceVsMatchMean"),
)

# Public-match baseline means used as fallback during single-player inference when
# full lobby rows are unavailable (synchronized with reports/cheater_rules_audit.json).
DEFAULT_GLOBAL_MATCH_MEANS: dict[str, float] = {
    "kills": 0.911843,
    "damageDealt": 129.277854,
    "headshotKills": 0.22379,
    "walkDistance": 1153.856843,
}

CHEATER_RULES: dict[str, int | float] = {
    "aimbot_headshot_kills_min": 7,  # with headshotRate == 1.0
    "aimbot_high_kill_min": 15,  # with headshotRate >= 0.80
    "aimbot_high_kill_hs_rate_min": 0.80,
    "max_kills_single_match": 28,
    "max_longest_kill_m": 950.0,
    "zero_dist_kills_min": 1,  # when totalDistance == 0.0
    "max_walk_dist_m": 12000.0,
    "max_ride_dist_m": 25000.0,
    "max_swim_dist_m": 3000.0,
    "max_walk_speed_mps": 6.5,  # with walkDistance >= 1000.0
    "max_walk_speed_min_dist_m": 1000.0,
    "max_weapons_acquired": 30,
    "max_heals": 30,
    "max_boosts": 18,
    "max_damage_dealt": 3000.0,
    "max_road_kills": 6,
    "lobby_wipe_pct_min": 0.80,
    "lobby_wipe_kills_min": 10,
}

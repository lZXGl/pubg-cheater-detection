# PUBG Cheater Detection (Rule-Based Anomaly Flagging) — Machine Learning Course Project

End-to-end imbalanced binary classification pipeline detecting physically impossible and behaviorally anomalous gameplay across **4.45M** PUBG player match records (Kaggle PUBG Finish Placement Prediction dataset), filtered to pure standard public matches and evaluated with strict **matchId-grouped** cross-validation and held-out testing across a clean **8-Model Lineup (6 Studied + 2 Bonus)**.

> **Honest Scope & Labeling Policy**: Because Kaggle's PUBG dataset does not ship an official anti-cheat ban column, target labels (`is_cheater`) represent a **rule-based anomaly flag** constructed from **15 gamer-vetted domain physical/statistical rules** (including `lobby_wipe_80pct`). Full-feature supervised models therefore learn to reproduce those 15 anomaly rules; establishing true real-world cheating precision requires independent verified ban labels from game-server anti-cheat systems. All model predictions are treated strictly as **Flagged for Review** triage alerts routed to human analysts — **never automated bans**.

### Methodological Notes (Outliers & Telemetry Scope)
- **Outlier Policy:** Extreme gameplay values (e.g., `kills >= 28`, `walkSpeed > 6.5 m/s`, `longestKill >= 950m`, `heals >= 30`) are **intentionally retained** as primary anomaly signals rather than clipped or removed via IQR/Z-score filters.
- **Telemetry Scope (Wallhacks / Raw Gaps):** Kaggle's tabular match summary lacks **FOV/line-of-sight telemetry** (needed to detect wallhacks/ESP), **shot accuracy**, and **per-player survival time** (only total `matchDuration` is logged).

## Project Highlights & Rubric Mapping

| Rubric Area | Implementation | Artifact |
|---|---|---|
| **Data Cleaning & Physical Domain Rules** | Dropped 1 NaN + 1,146 corrupted rows + **35,260 custom/event lobby rows** (`4,410,559` valid standard public-match rows across `solo`, `solo-fpp`, `duo`, `duo-fpp`, `squad`, `squad-fpp`); audited **15 gamer-vetted physical anomaly rules** (including `lobby_wipe_80pct`, `0` dead rules) producing **1,488** rule-based anomaly flags (`0.0337%`) without false-flagging pro players (`23–25` kills) | `src/data_prep.py`, `reports/cheater_rules_audit.json` |
| **Stratified Retention Sampling** | Retained 100% of rule-flagged rows (`1,488`) + `498,512` match-type-stratified clean rows (`500,000` total, `0.2976%` prevalence, `8.82x` lift) | `data/processed/pubg_500k.parquet` |
| **Zero Match-ID Leakage Split & CV** | **`StratifiedGroupKFold(n_splits=5)` grouped by `matchId`** (`400,000` train across `37,648` matches / `100,000` reserved test across `9,413` matches; **`0` shared `matchId`s**); all `GridSearchCV`, model selection, and OOF threshold sweeps use **3-fold `StratifiedGroupKFold` grouped by `matchId`** | `src/train_models.py`, `models/model_metadata.json` |
| **Leak-Free & Match-Relative Feature Engineering** | 25 raw + 8 gameplay ratios + **4 match-relative lobby context features** (`killsVsMatchMean`, `damageVsMatchMean`, `headshotKillsVsMatchMean`, `walkDistanceVsMatchMean`) + `matchTypeGroup` (`38` input -> `40` transformed); `ColumnTransformer` fit on train folds only | `src/features.py` |
| **Clean 8-Model Lineup (6 Studied + 2 Bonus)** | **6 Studied:** `DecisionTree (Entropy)` (balanced + tuned depth/leaf), `DecisionTree (CART / Gini)` (SMOTE + post-pruning `ccp_alpha`), `RandomForestClassifier` (balanced + tuned `n_estimators`/`max_depth`), `LogisticRegression` (SMOTE + tuned `C`), `GaussianNB` (tuned `var_smoothing`), `BernoulliNB` (tuned `alpha`). **2 Bonus (not in course notes):** `XGBClassifier`, `LGBMClassifier` | `src/train_models.py`, `reports/model_comparison.csv` |
| **Strict CV-Only Selection & OOF Thresholding** | Winner selected **strictly via highest 3-fold match-grouped training `cv_f1`** (test set reserved for a single final evaluation); OOF threshold calibrated strictly on grouped training folds; full-precision **`float64`** test probabilities exported | `reports/gridsearch_results.json`, `reports/test_predictions.parquet`, `models/model_metadata.json` |
| **Purified 14-Feature Behavioral Ablation** | Stripped all **24** rule-thresholded, derived, match-relative & reconstructor features (including **`killPlaceToKills`** and **`matchDuration`**); purified 14-feature **`XGBClassifier`** still reaches **0.8784 ROC-AUC** (`0.1278` PR-AUC, `0.2044` F1 @ `0.94`) and `LogisticRegression` reaches **0.8008 ROC-AUC** | `reports/ablation_results.json`, `models/behavioral_cheater_detector.joblib` |
| **Explainability, Visualizations, Notebook & Tests** | Native exact **TreeSHAP** (`top_contributions`) in `predict_player()`, 7 high-DPI publication figures, executed narrative notebook (`0` errors), and hardened `pytest` suite (`17` tests) | `src/predict.py`, `reports/figures/`, `notebooks/PUBG_Cheater_Detection.ipynb`, `tests/` |
| **PUBG Anti-Cheat ML Console (`FastAPI`)** | Tactical dark web interface (`Live Scanner`, `Model Arena`, `Threshold Lab`, `Beat the Model`, hardened Batch CSV with 400/413/422 validation) backed by live inference, TreeSHAP drivers & 100K reserved test predictions | `app/server.py`, `app/static/`, `tests/test_gui_api.py` |

## Key Results — 8 Models Ranked by 3-Fold Match-Grouped Training CV F1

Evaluated **once** on the reserved match-grouped test set (`100,000` public rows across `9,413` unseen `matchId`s: **`297` rule-flagged**, **`99,703` clean**, **`0` shared `matchId`s** with train).

| Model | Category | Best Tuned Hyperparameters | 3-Fold CV F1 | Test Precision | Test Recall | Test F1 | ROC-AUC | PR-AUC | FP | FPR |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DecisionTree (Entropy)** *(CV Winner @ 0.50)* | **Studied (Winner)** | `max_depth=20, min_samples_leaf=1` | **0.9703** | **0.9831** | **0.9764** | **0.9797** | **0.9882** | **0.9600** | **5** | **0.000050** |
| DecisionTree (CART / Gini) | Studied | `SMOTE(0.10), ccp_alpha=0.0, max_depth=20` | 0.9671 | 0.9732 | **0.9798** | 0.9765 | 0.9899 | 0.9536 | 8 | 0.000080 |
| LGBMClassifier | Bonus | `n_estimators=300, lr=0.1, num_leaves=31` | 0.9505 | 0.9549 | 0.9259 | 0.9402 | 0.9991 | 0.9785 | 13 | 0.000130 |
| XGBClassifier | Bonus | `n_estimators=300, max_depth=6, lr=0.1` | 0.9456 | 0.9550 | 0.9293 | 0.9420 | 0.9996 | 0.9751 | 13 | 0.000130 |
| RandomForestClassifier | Studied | `n_estimators=200, max_depth=20` | 0.9263 | 0.9682 | 0.9226 | 0.9448 | **1.0000** | **0.9941** | 9 | 0.000090 |
| LogisticRegression | Studied | `SMOTE(0.10), C=0.1` | 0.4764 | 0.3101 | 0.8855 | 0.4594 | 0.9965 | 0.7077 | 585 | 0.005867 |
| GaussianNB | Studied | `var_smoothing=1.0` | 0.1620 | 0.0866 | 0.8451 | 0.1571 | 0.9207 | 0.1994 | 2,647 | 0.026549 |
| BernoulliNB | Studied | `alpha=10.0` | 0.0150 | 0.0073 | 0.4747 | 0.0145 | 0.7765 | 0.0093 | 19,061 | 0.191178 |
| *XGBClassifier (Purified 14-Feat Ablation @ 0.94)* | *Ablation* | *`n_estimators=300, max_depth=6, lr=0.05`* | *—* | *0.2069* | *0.2020* | *0.2044* | ***0.8784*** | *0.1278* | *230* | *0.002307* |
| *LogisticRegression (Purified 14-Feat Ablation @ 0.93)* | *Ablation* | *`class_weight='balanced'`* | *—* | *0.1074* | *0.0875* | *0.0965* | *0.8008* | *0.0342* | *216* | *0.002166* |

> **CV-Selected Production Winner**: Selected strictly via highest 3-fold `StratifiedGroupKFold` (`matchId`-grouped) training CV F1 (**`0.9703`**) without peeking at the reserved test set, **`DecisionTree (Entropy)`** (`max_depth=20, min_samples_leaf=1, class_weight='balanced'`) also achieves the highest reserved test F1 (**`0.9797`**), **98.31% precision**, **97.64% recall** (`290 / 297` rule-flagged caught), **0.9882 ROC-AUC**, **0.9600 PR-AUC**, and only **5 false alarms out of 99,703 clean players** (`FPR = 0.000050`, `0.0050%`) at OOF-optimal threshold **`0.50`**. Among Studied ensembles, **`RandomForestClassifier`** achieves the top overall continuous probability ranking (`PR-AUC = 0.9941`, `ROC-AUC = 1.0000`, `Test F1 = 0.9448`, `FP = 9`). Among the 2 Bonus B1 boosted ensembles not in course notes, **`LGBMClassifier`** leads bonus CV F1 (`0.9505`) and bonus PR-AUC (`0.9785`, `ROC-AUC = 0.9991`, `Test F1 = 0.9402`, `FP = 13`) while **`XGBClassifier`** reaches `CV F1 = 0.9456`, `Test F1 = 0.9420`, `ROC-AUC = 0.9996`, `PR-AUC = 0.9751`, `FP = 13`.

## Setup & Commands

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Data cleaning, public-mode filtering, match-relative features, 15-rule labeling & 500K sampling
uv run python -m src.data_prep

# 3. Train the clean 8-model lineup (6 studied + 2 bonus) + purified 14-feature ablation (matchId-grouped CV)
uv run python -m src.train_models

# 4. Generate all 7 evaluation figures
uv run python -m src.evaluate

# 5. Run end-to-end ML & hardened API verification tests
uv run pytest -v

# 6. Launch PUBG Anti-Cheat ML interactive GUI (http://127.0.0.1:8000)
uv run uvicorn app.server:app --host 127.0.0.1 --port 8000
```

### Quick Single-Player Inference (with Native Exact TreeSHAP Explanations)

```python
from src.predict import predict_player

result = predict_player({
    "kills": 14,
    "headshotKills": 14,
    "walkDistance": 2500.0,
    "damageDealt": 1500.0,
    "longestKill": 180.0,
    "matchDuration": 1500,
    "killPlace": 1,
    "winPlacePerc": 0.95,
})
print(result["label"], result["probability"], result["triggered_rules"], result["top_contributions"])
```

## Folder Structure

```text
pubg-cheater-detection/
├── app/
│   ├── server.py                               # FastAPI REST & static server (strict 400/413/422 validation)
│   └── static/                                 # Interactive tactical UI (index.html, styles.css, app.js)
├── data/
│   ├── raw/train_V2.csv                        # Raw Kaggle PUBG dataset (4.45M rows)
│   └── processed/pubg_500k.parquet             # Cleaned 500K public-match dataset (100% rule-flagged retained)
├── models/
│   ├── best_cheater_detector.joblib            # CV-selected DecisionTree (Entropy) production pipeline
│   ├── behavioral_cheater_detector.joblib      # Purified 14-feature behavioral ablation pipeline (XGBoost)
│   └── model_metadata.json                     # Grouped split proof, CV criterion, thresholds, metrics, schemas
├── notebooks/
│   └── PUBG_Cheater_Detection.ipynb            # Executed end-to-end narrative notebook (0 errors)
├── reports/
│   ├── figures/                                # 7 high-DPI PNG evaluation charts
│   ├── cheater_rules_audit.json                # Full 4.41M public-match cleaning & 15-rule audit
│   ├── model_comparison.csv                    # Clean 8-model lineup (6 studied + 2 bonus, grouped cv_f1 + test)
│   ├── gridsearch_results.json                 # 3-fold StratifiedGroupKFold CV tuning grids & results
│   ├── ablation_results.json                   # Purified 14-feature anti-leakage behavioral ablation metrics
│   ├── test_predictions.parquet                # Reserved 100K float64 probabilities per model
│   └── viva_discussion_guide.md                # Course defense / viva Q&A guide
├── src/
│   ├── config.py                               # Paths, random seed, 6 public modes, 15 gamer-vetted rules
│   ├── features.py                             # Feature lists (38 full, 14 purified behavioral), ColumnTransformer
│   ├── data_prep.py                            # Cleaning, public-mode filtering, 15-rule labeling, 500K sampling
│   ├── train_models.py                         # Match-grouped 8-model suite, CV-only selection, SMOTE, ablation
│   ├── evaluate.py                             # Publication-grade chart generator
│   └── predict.py                              # Reusable single-player inference + exact TreeSHAP helper
├── tests/
│   ├── test_gui_api.py                         # FastAPI GUI & hardened input validation tests
│   └── test_pipeline.py                        # Pytest ML pipeline, leakage, float64 & notebook tests
├── pyproject.toml
└── README.md
```

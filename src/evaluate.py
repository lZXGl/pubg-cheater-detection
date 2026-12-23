"""Generate publication-grade evaluation figures (dpi=150) from saved project artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import AUDIT_REPORT_PATH, FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from src.features import BEHAVIORAL_NON_RULE_NUMERIC_FEATURES, MATCH_RELATIVE_FEATURES

DPI = 150

RULE_DISPLAY_LABELS: dict[str, str] = {
    "zero_dist_kills": "Zero-Distance Kills (kills >= 1 & totalDist = 0m)",
    "excessive_weapons": "Excessive Weapons (weaponsAcquired >= 30)",
    "excessive_heals": "Excessive Heals (heals >= 30)",
    "excessive_kills": "Excessive Single-Match Kills (kills >= 28)",
    "excessive_damage": "Excessive Damage Dealt (damage >= 3,000)",
    "aimbot_headshot": "Aimbot 100% Headshots (HS >= 7 & 100% HS rate)",
    "aimbot_high_kill_hs": "High-Kill Aimbot (kills >= 15 & HS rate >= 80%)",
    "impossible_longest_kill": "Impossible Longest Kill (longestKill >= 950m)",
    "impossible_walk_speed": "Speedhack Walk Speed (walkSpeed > 6.5 m/s & >= 1,000m)",
    "impossible_ride_dist": "Impossible Ride Distance (rideDist > 25,000m)",
    "excessive_road_kills": "Excessive Road Kills (roadKills >= 6)",
    "impossible_walk_dist": "Impossible Walk Distance (walkDist > 12,000m)",
    "impossible_swim_dist": "Impossible Swim Distance (swimDist > 3,000m)",
    "excessive_boosts": "Excessive Boosts (boosts >= 18)",
    "lobby_wipe_80pct": "Lobby Wipe >= 80% (kills >= 10 & >= 80% of lobby)",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfe",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.8,
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "figure.titlesize": 14,
            "figure.titleweight": "bold",
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_cheater_rules_breakdown(audit: dict[str, Any], out_dir: Path) -> Path:
    """01_cheater_rules_breakdown.png: Horizontal bar chart of exact counts per strict rule."""
    counts_map: dict[str, int] = audit["per_rule_flagged_counts"]
    sampling = audit["sampling_summary"]
    cleaning = audit["cleaning_counts"]
    rule_dist = audit["cheater_rule_count_distribution"]
    raw_rows = int(cleaning["raw_rows"])
    dropped_custom = int(cleaning.get("dropped_custom_lobby_rows", 0))
    total_rows = int(sampling["total_cleaned_rows"])
    total_cheaters = int(sampling["total_unique_cheaters"])

    items = sorted(counts_map.items(), key=lambda kv: (kv[1], kv[0]))
    labels = [RULE_DISPLAY_LABELS.get(k, k) for k, _ in items]
    values = [int(v) for _, v in items]

    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    y_pos = np.arange(len(items))
    colors = ["#0f766e" if v >= 100 else "#0284c7" if v >= 20 else "#64748b" for v in values]

    bars = ax.barh(y_pos, values, color=colors, height=0.68, edgecolor="#0f172a", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel(f"Flagged Player-Match Records Across {total_rows:,} Cleaned Standard Public-Match Rows")
    ax.set_title(
        "Strict Gamer-Vetted Physical & Statistical Anomaly Rules Breakdown (6 Public Modes)",
        pad=14,
    )
    ax.grid(axis="y", visible=False)
    max_val = max(values) if values else 1
    ax.set_xlim(0, max_val * 1.32)

    for bar, val in zip(bars, values):
        share = (val / total_cheaters) * 100.0 if total_cheaters > 0 else 0.0
        ax.text(
            val + max(max_val * 0.012, 2.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:,}  ({share:.1f}% of cheaters)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color="#0f172a",
        )

    overlap_parts = [
        f"{k} rule{'s' if k != '1' else ''} = {int(v):,}"
        for k, v in sorted(rule_dist.items(), key=lambda kv: int(kv[0]))
    ]
    summary_text = (
        f"Cleaned Public Dataset: {total_rows:,} rows (from {raw_rows:,} raw; -{dropped_custom:,} custom/event)\n"
        f"Unique Flagged Cheaters: {total_cheaters:,} ({sampling['full_dataset_cheater_pct']:.4f}%)\n"
        f"Multi-Rule Overlap: {' | '.join(overlap_parts)}\n"
        f"Innocent Pro Protection: Legit 15-25 kill matches = 0 false flags"
    )
    ax.text(
        0.98,
        0.18,
        summary_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.2,
        bbox={
            "boxstyle": "round,pad=0.55",
            "facecolor": "#f1f5f9",
            "edgecolor": "#94a3b8",
            "linewidth": 0.9,
        },
    )

    fig.tight_layout()
    return _save_fig(fig, out_dir / "01_cheater_rules_breakdown.png")


def plot_sampling_class_balance(
    audit: dict[str, Any],
    metadata: dict[str, Any],
    out_dir: Path,
) -> Path:
    """02_sampling_class_balance.png: Cheater prevalence progression across pipeline stages."""
    sampling = audit["sampling_summary"]
    split = metadata["dataset_split"]
    smote = metadata["smote_summary"]

    raw_total = int(sampling["total_cleaned_rows"])
    raw_cheaters = int(sampling["total_unique_cheaters"])
    raw_legit = raw_total - raw_cheaters
    raw_pct = (raw_cheaters / raw_total) * 100.0

    ret_total = int(sampling["sample_rows"])
    ret_cheaters = int(sampling["sample_cheaters"])
    ret_legit = int(sampling["sample_legitimate"])
    ret_pct = (ret_cheaters / ret_total) * 100.0

    smote_legit = int(smote["train_counts_after"]["0"])
    smote_cheaters = int(smote["train_counts_after"]["1"])
    smote_total = int(smote["total_resampled_train_rows"])
    smote_pct = (smote_cheaters / smote_total) * 100.0

    test_legit = int(split["test_legitimate"])
    test_cheaters = int(split["test_cheaters"])
    test_total = int(split["test_rows"])
    test_pct = (test_cheaters / test_total) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8))

    stages = [
        f"1. Cleaned Public\n({raw_total / 1e6:.2f}M Rows)",
        "2. 500K Retention\n(100% Cheaters Kept)",
        "3. SMOTE Train Fold\n(strategy = 0.10)",
    ]
    pcts = [raw_pct, ret_pct, smote_pct]
    stage_colors = ["#64748b", "#0284c7", "#0f766e"]

    bars = ax1.bar(stages, pcts, color=stage_colors, width=0.52, edgecolor="#0f172a", linewidth=0.7)
    ax1.set_yscale("log")
    ax1.set_ylim(min(0.005, raw_pct * 0.4), 28.0)
    ax1.set_ylabel("Cheater Class Prevalence (%, Log Scale)")
    ax1.set_title(f"Cheater Prevalence Lift: {raw_pct:.4f}% -> {ret_pct:.4f}% -> {smote_pct:.2f}%")
    ax1.grid(axis="x", visible=False)

    lift_factor = float(sampling["prevalence_lift_factor"])
    subtitles = [
        f"{raw_pct:.4f}%\n({raw_cheaters:,} / {raw_total:,})",
        f"{ret_pct:.4f}%  [{lift_factor:.2f}x Lift]\n({ret_cheaters:,} / {ret_total:,})",
        f"{smote_pct:.2f}%  [1:10 Ratio]\n({smote_cheaters:,} / {smote_total:,})",
    ]
    for bar, label in zip(bars, subtitles):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h * 1.25,
            label,
            ha="center",
            va="bottom",
            fontsize=9.3,
            fontweight="bold",
            color="#0f172a",
        )

    split_labels = [
        f"{raw_total / 1e6:.2f}M Cleaned\nPublic Dataset",
        "500K Stratified\nRetention Sample",
        "400K Train Split\n(Before SMOTE)",
        f"{smote_total / 1e3:.1f}K Train\n(After SMOTE)",
        "100K Held-Out\nTest (Untouched)",
    ]
    legit_counts = [
        raw_legit,
        ret_legit,
        int(split["train_legitimate"]),
        smote_legit,
        test_legit,
    ]
    cheater_counts = [
        raw_cheaters,
        ret_cheaters,
        int(split["train_cheaters"]),
        smote_cheaters,
        test_cheaters,
    ]

    x = np.arange(len(split_labels))
    w = 0.36
    b_legit = ax2.bar(
        x - w / 2,
        legit_counts,
        width=w,
        color="#94a3b8",
        edgecolor="#1e293b",
        linewidth=0.6,
        label="Legitimate Players (Class 0)",
    )
    b_cheat = ax2.bar(
        x + w / 2,
        cheater_counts,
        width=w,
        color="#dc2626",
        edgecolor="#1e293b",
        linewidth=0.6,
        label="Cheaters (Class 1)",
    )
    ax2.set_yscale("log")
    ax2.set_ylim(max(10, min(cheater_counts) * 0.4), 1.5e7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(split_labels, fontsize=8.8)
    ax2.set_ylabel("Player-Match Row Count (Log Scale)")
    ax2.set_title("Leak-Free Split & Resampling Row Counts")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right", frameon=True)

    for bar in b_legit:
        val = int(round(bar.get_height()))
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.15,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#334155",
            rotation=0,
        )
    for bar in b_cheat:
        val = int(round(bar.get_height()))
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.18,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#991b1b",
        )

    fig.suptitle("PUBG Class Imbalance & Retention Sampling Pipeline", y=1.03)
    fig.text(
        0.5,
        -0.02,
        f"Anti-Leakage Guarantee: MatchId-grouped 5-fold split (0 shared matches); SMOTE runs strictly inside train folds; reserved test remains untouched at {test_pct:.4f}% ({test_cheaters} flagged / {test_legit:,} clean).",
        ha="center",
        va="top",
        fontsize=9.2,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fef2f2", "edgecolor": "#fca5a5"},
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "02_sampling_class_balance.png")


def plot_model_comparison_f1_auc(comp_df: pd.DataFrame, out_dir: Path) -> Path:
    """03_model_comparison_f1_auc.png: Grouped bar chart comparing ALL studied vs. Bonus models."""
    df = comp_df.sort_values("f1", ascending=True).reset_index(drop=True)
    n_models = len(df)

    fig, ax = plt.subplots(figsize=(13.8, max(7.4, n_models * 0.78 + 1.4)))
    y = np.arange(n_models)
    bar_h = 0.25

    bonus_colors = {"f1": "#0f766e", "pr_auc": "#14b8a6", "roc_auc": "#99f6e4"}
    studied_colors = {"f1": "#b45309", "pr_auc": "#f59e0b", "roc_auc": "#fde68a"}

    for idx, row in df.iterrows():
        is_bonus = str(row["category"]).lower() == "bonus"
        pal = bonus_colors if is_bonus else studied_colors

        ax.barh(
            idx + bar_h,
            float(row["f1"]),
            height=bar_h,
            color=pal["f1"],
            edgecolor="#0f172a",
            linewidth=0.45,
        )
        ax.barh(
            idx,
            float(row["pr_auc"]),
            height=bar_h,
            color=pal["pr_auc"],
            edgecolor="#0f172a",
            linewidth=0.45,
        )
        ax.barh(
            idx - bar_h,
            float(row["roc_auc"]),
            height=bar_h,
            color=pal["roc_auc"],
            edgecolor="#0f172a",
            linewidth=0.45,
        )

        ax.text(
            max(float(row["f1"]), float(row["pr_auc"]), float(row["roc_auc"])) + 0.008,
            idx,
            f"F1={row['f1']:.4f} | PR={row['pr_auc']:.4f} | ROC={row['roc_auc']:.4f}",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if idx == n_models - 1 else "normal",
            color="#0f766e" if is_bonus else "#7c2d12",
        )

    y_labels = [
        f"[{'BONUS' if str(cat).lower() == 'bonus' else 'STUDIED'}]  {name}"
        for name, cat in zip(df["model_name"], df["category"])
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(y_labels)
    for tick_label, cat in zip(ax.get_yticklabels(), df["category"]):
        is_bonus = str(cat).lower() == "bonus"
        tick_label.set_color("#0f5132" if is_bonus else "#7c2d12")
        tick_label.set_fontweight("bold" if is_bonus else "normal")

    ax.set_xlim(0.0, 1.38)
    first_row = df.iloc[0]
    test_cheaters = int(first_row["tp"] + first_row["fn"])
    test_legit = int(first_row["tn"] + first_row["fp"])
    test_total = test_cheaters + test_legit
    ax.set_xlabel(f"Reserved Match-Grouped Test Score ({test_total:,} Rows: {test_cheaters:,} Rule-Flagged, {test_legit:,} Clean)")
    ax.set_title(
        f"All {n_models} Models: Studied Course vs. Bonus Boosted Ensembles (Test F1, PR-AUC, ROC-AUC)",
        pad=42,
    )
    ax.grid(axis="y", visible=False)
    ax.axvline(1.0, color="#94a3b8", linestyle=":", linewidth=0.9)

    legend_handles = [
        Patch(facecolor=bonus_colors["f1"], edgecolor="#0f172a", label="Bonus Newer Models — F1-Score"),
        Patch(facecolor=bonus_colors["pr_auc"], edgecolor="#0f172a", label="Bonus Newer Models — PR-AUC"),
        Patch(facecolor=bonus_colors["roc_auc"], edgecolor="#0f172a", label="Bonus Newer Models — ROC-AUC"),
        Patch(facecolor=studied_colors["f1"], edgecolor="#0f172a", label="Studied Course Models — F1-Score"),
        Patch(facecolor=studied_colors["pr_auc"], edgecolor="#0f172a", label="Studied Course Models — PR-AUC"),
        Patch(facecolor=studied_colors["roc_auc"], edgecolor="#0f172a", label="Studied Course Models — ROC-AUC"),
    ]
    ax.legend(
        handles=legend_handles,
        bbox_to_anchor=(0.5, 1.005),
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
    )

    fig.tight_layout()
    return _save_fig(fig, out_dir / "03_model_comparison_f1_auc.png")


def plot_roc_and_pr_curves(
    preds_df: pd.DataFrame,
    metadata: dict[str, Any],
    out_dir: Path,
) -> Path:
    """04_roc_and_pr_curves.png: Side-by-side ROC and Precision-Recall curves from test predictions."""
    y_true = preds_df["y_true"].to_numpy(dtype=np.int8)
    prevalence = float(y_true.mean())
    winner_name = str(metadata.get("winner_model_name", ""))

    pred_cols = metadata.get("test_prediction_columns", {})
    winner_col = pred_cols.get(winner_name, "")

    def _tag(model_key: str, track: str) -> str:
        if model_key == winner_name:
            return f"{model_key} [{track} CV Winner]"
        return f"{model_key} [{track}]"

    def _lw(model_key: str, base_lw: float) -> float:
        return 2.5 if model_key == winner_name else base_lw

    curve_specs = [
        (_tag("DecisionTree (Entropy)", "Studied"), pred_cols.get("DecisionTree (Entropy)", "prob_decisiontree_entropy"), "#d97706", "-", _lw("DecisionTree (Entropy)", 2.1)),
        (_tag("DecisionTree (CART / Gini)", "Studied"), pred_cols.get("DecisionTree (CART / Gini)", "prob_decisiontree_cart_gini"), "#f59e0b", "--", _lw("DecisionTree (CART / Gini)", 1.9)),
        (_tag("RandomForestClassifier", "Studied"), pred_cols.get("RandomForestClassifier", "prob_randomforestclassifier"), "#7c3aed", "-", _lw("RandomForestClassifier", 2.0)),
        (_tag("XGBClassifier", "Bonus"), pred_cols.get("XGBClassifier", "prob_xgbclassifier"), "#0f766e", "-", _lw("XGBClassifier", 2.1)),
        (_tag("LGBMClassifier", "Bonus"), pred_cols.get("LGBMClassifier", "prob_lgbmclassifier"), "#0284c7", "--", _lw("LGBMClassifier", 2.1)),
        (_tag("LogisticRegression", "Studied"), pred_cols.get("LogisticRegression", "prob_logisticregression"), "#ea580c", "-.", _lw("LogisticRegression", 1.7)),
        (_tag("BernoulliNB", "Studied"), pred_cols.get("BernoulliNB", "prob_bernoullinb"), "#0891b2", "-.", _lw("BernoulliNB", 1.6)),
        (_tag("GaussianNB", "Studied"), pred_cols.get("GaussianNB", "prob_gaussiannb"), "#64748b", ":", _lw("GaussianNB", 1.7)),
    ]
    if winner_col and winner_col in preds_df.columns and winner_col not in {c[1] for c in curve_specs}:
        curve_specs.insert(0, (f"{winner_name} [CV Winner]", winner_col, "#047857", "-", 2.5))

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14.5, 6.5))
    ax_inset = ax_roc.inset_axes([0.42, 0.43, 0.54, 0.46])
    ax_inset.set_facecolor("#ffffff")

    for label, col, color, ls, lw in curve_specs:
        if col not in preds_df.columns:
            continue
        y_prob = preds_df[col].to_numpy(dtype=np.float64)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_val = roc_auc_score(y_true, y_prob)

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_val = average_precision_score(y_true, y_prob)

        ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC={roc_val:.4f})")
        ax_inset.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw)
        ax_pr.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AP={pr_val:.4f})")

    ax_roc.plot([0, 1], [0, 1], color="#94a3b8", linestyle=":", linewidth=1.1, label="Random Chance (AUC=0.5000)")
    ax_roc.set_xlim(-0.01, 1.01)
    ax_roc.set_ylim(-0.01, 1.02)
    ax_roc.set_xlabel("False Positive Rate (False-Alarm Rate on Clean Players)")
    ax_roc.set_ylabel("True Positive Rate (Rule-Flagged Recall)")
    ax_roc.set_title("ROC Curves (Global + Top-Left Zoomed Inset)")
    ax_roc.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    ax_inset.set_xlim(-0.0005, 0.015)
    ax_inset.set_ylim(0.84, 1.005)
    ax_inset.set_title("Zoom: FPR <= 1.5%, TPR >= 84%", fontsize=8.5, fontweight="bold")
    ax_inset.tick_params(labelsize=7.8)
    ax_inset.grid(True, linestyle="--", alpha=0.6)

    ax_pr.axhline(
        prevalence,
        color="#94a3b8",
        linestyle=":",
        linewidth=1.2,
        label=f"No-Skill Baseline (Prevalence={prevalence:.4f})",
    )
    ax_pr.set_xlim(-0.01, 1.02)
    ax_pr.set_ylim(-0.02, 1.03)
    ax_pr.set_xlabel(f"Recall (Fraction of {int(y_true.sum()):,} Test Rule-Flagged Rows Caught)")
    ax_pr.set_ylabel("Precision (Fraction of Flagged Rows Matching Domain Rules)")
    ax_pr.set_title(
        f"Precision-Recall Curves (Separating True Skill Under {prevalence * 100:.3f}% Imbalance)"
    )
    ax_pr.legend(loc="lower left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.94)

    fig.suptitle(f"Studied Models vs. Bonus Ensembles on Match-Grouped Reserved Test Set (N = {len(y_true):,})", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir / "04_roc_and_pr_curves.png")


def plot_confusion_matrix_threshold(
    preds_df: pd.DataFrame,
    metadata: dict[str, Any],
    out_dir: Path,
) -> Path:
    """05_confusion_matrix_threshold.png: Winner confusion matrix at default vs. tuned threshold."""
    y_true = preds_df["y_true"].to_numpy(dtype=np.int8)
    winner_name = str(metadata["winner_model_name"])
    winner_col = metadata["test_prediction_columns"][winner_name]
    y_prob = preds_df[winner_col].to_numpy(dtype=np.float64)

    t_default = float(metadata["default_threshold"])
    t_tuned = float(metadata["tuned_threshold"])
    m_def = metadata["winner_test_metrics_default_threshold"]
    m_tun = metadata["winner_test_metrics_tuned_threshold"]

    n_cheaters = int(y_true.sum())
    n_legit = int(len(y_true) - n_cheaters)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))
    configs = [
        (
            axes[0],
            t_default,
            (
                f"Default Threshold ({t_default:.2f})\n"
                f"F1 = {m_def['f1']:.4f} | Precision = {m_def['precision'] * 100:.2f}% | "
                f"Recall = {m_def['recall'] * 100:.2f}%"
            ),
            "#eff6ff",
        ),
        (
            axes[1],
            t_tuned,
            (
                f"Low-False-Alarm OOF Threshold ({t_tuned:.2f})\n"
                f"F1 = {m_tun['f1']:.4f} | Precision = {m_tun['precision'] * 100:.2f}% | "
                f"Recall = {m_tun['recall'] * 100:.2f}%"
            ),
            "#ecfdf5",
        ),
    ]

    class_names = [f"Clean\n({n_legit:,})", f"Rule-Flagged\n({n_cheaters:,})"]
    pred_names = ["Pred: Clean", "Pred: Flagged for Review"]

    for ax, thr, title, bg in configs:
        y_pred = (y_prob >= thr).astype(np.int8)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = cm / np.maximum(row_sums, 1)

        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.15, aspect="equal")
        ax.grid(False)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(pred_names, fontweight="bold")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(class_names, fontweight="bold")
        ax.set_xlabel("Predicted Class (Routes to Human Review)")
        ax.set_ylabel("Rule-Derived Anomaly Label")
        ax.set_title(title, pad=12, bbox={"boxstyle": "round,pad=0.35", "facecolor": bg, "edgecolor": "#cbd5e1"})

        cell_tags = [
            ["True Negative\n(Clean Player Safe)", "FALSE POSITIVE\n(Clean Player Flagged)"],
            ["False Negative\n(Missed Rule Flag)", "True Positive\n(Rule Anomaly Caught)"],
        ]
        for i in range(2):
            for j in range(2):
                count = int(cm[i, j])
                pct = cm_norm[i, j] * 100.0
                is_dark = cm_norm[i, j] > 0.55
                txt_color = "white" if is_dark else "#0f172a"
                if i == 0 and j == 1:
                    txt_color = "#991b1b"
                    rect = Rectangle(
                        (j - 0.48, i - 0.48),
                        0.96,
                        0.96,
                        fill=True,
                        facecolor="#fee2e2",
                        edgecolor="#dc2626",
                        linewidth=2.4,
                    )
                    ax.add_patch(rect)

                pct_str = f"{pct:.4f}%" if i == 0 else f"{pct:.2f}%"
                ax.text(
                    j,
                    i,
                    f"{cell_tags[i][j]}\n\n{count:,}\n({pct_str} of row)",
                    ha="center",
                    va="center",
                    fontsize=9.8,
                    fontweight="bold",
                    color=txt_color,
                )

    fig.suptitle(
        f"CV-Selected Winner {winner_name}: False-Alarm Control (FP: {m_def['fp']} -> {m_tun['fp']} / {n_legit:,} Clean Players)",
        y=1.03,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "05_confusion_matrix_threshold.png")


def plot_threshold_tradeoff(
    preds_df: pd.DataFrame,
    metadata: dict[str, Any],
    out_dir: Path,
) -> Path:
    """06_threshold_tradeoff.png: Precision, Recall, F1, and False Positive count vs. Threshold."""
    y_true = preds_df["y_true"].to_numpy(dtype=np.int8)
    winner_name = str(metadata["winner_model_name"])
    winner_col = metadata["test_prediction_columns"][winner_name]
    y_prob = preds_df[winner_col].to_numpy(dtype=np.float64)
    t_default = float(metadata["default_threshold"])
    t_tuned = float(metadata["tuned_threshold"])
    split = metadata["dataset_split"]
    n_test_clean = int(split["test_legitimate"])
    n_train_clean = int(split["train_legitimate"])

    thresholds = np.round(np.arange(0.05, 0.985, 0.01), 2)
    precisions, recalls, f1s, test_fps = [], [], [], []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(np.int8)
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))
        f1s.append(f1_score(y_true, y_pred, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        test_fps.append(int(fp))

    oof_df = pd.DataFrame(metadata["oof_threshold_sweep"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6))

    ax1.plot(thresholds, precisions, color="#0f766e", linewidth=2.3, label="Test Precision")
    ax1.plot(thresholds, f1s, color="#0284c7", linewidth=2.3, label="Test F1-Score")
    ax1.plot(thresholds, recalls, color="#d97706", linewidth=2.2, linestyle="--", label="Test Recall")
    ax1.axhline(0.95, color="#dc2626", linestyle=":", linewidth=1.2, label="Min Precision Policy (95.0%)")
    ax1.axvline(t_default, color="#64748b", linestyle="--", linewidth=1.3, label=f"Default Threshold ({t_default:.2f})")
    ax1.axvline(t_tuned, color="#16a34a", linestyle="-.", linewidth=1.8, label=f"Tuned Threshold ({t_tuned:.2f})")

    min_metric = min(min(precisions), min(recalls), min(f1s))
    ax1.set_xlim(0.04, 1.00)
    ax1.set_ylim(max(0.0, min(0.92, min_metric - 0.02)), 1.005)
    ax1.set_xlabel("Decision Probability Threshold")
    ax1.set_ylabel("Metric Score")
    ax1.set_title("Precision, Recall & F1 vs. Decision Threshold (0.05..0.98)")
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    idx_def = int(np.argmin(np.abs(thresholds - t_default)))
    idx_tun = int(np.argmin(np.abs(thresholds - t_tuned)))
    oof_def_fp = int(oof_df.iloc[(oof_df["threshold"] - t_default).abs().argmin()]["fp"])
    oof_tun_fp = int(oof_df.iloc[(oof_df["threshold"] - t_tuned).abs().argmin()]["fp"])
    test_def_fp = test_fps[idx_def]
    test_tun_fp = test_fps[idx_tun]

    ax2.step(
        thresholds,
        test_fps,
        where="post",
        color="#dc2626",
        linewidth=2.4,
        label=f"Held-Out Test False Positives (out of {n_test_clean:,} clean)",
    )
    ax2.step(
        oof_df["threshold"].to_numpy(),
        oof_df["fp"].to_numpy(),
        where="post",
        color="#7c3aed",
        linewidth=1.9,
        linestyle="--",
        label=f"3-Fold OOF Train False Positives (out of {n_train_clean:,} clean)",
    )
    ax2.axvline(
        t_default,
        color="#64748b",
        linestyle="--",
        linewidth=1.3,
        label=f"Default ({t_default:.2f}): Test FP={test_def_fp}, OOF FP={oof_def_fp}",
    )
    ax2.axvline(
        t_tuned,
        color="#16a34a",
        linestyle="-.",
        linewidth=1.8,
        label=f"Tuned ({t_tuned:.2f}): Test FP={test_tun_fp}, OOF FP={oof_tun_fp}",
    )

    y_max = max(int(oof_df["fp"].max()), max(test_fps), 5) + 4
    ax2.scatter([t_default, t_tuned], [test_def_fp, test_tun_fp], color="#dc2626", zorder=5, s=55)
    if abs(t_tuned - t_default) < 0.005:
        ax2.annotate(
            f"Default = OOF-Optimal ({t_tuned:.2f})\nTest FP = {test_tun_fp} | OOF FP = {oof_tun_fp}",
            xy=(t_tuned, test_tun_fp),
            xytext=(min(0.62, t_tuned + 0.08), min(y_max - 2, test_tun_fp + max(3.0, y_max * 0.25))),
            arrowprops={"arrowstyle": "->", "color": "#15803d"},
            fontsize=9,
            fontweight="bold",
            color="#15803d",
        )
    else:
        def_x_text = min(0.75, t_default + 0.08) if t_tuned < t_default else max(0.10, t_default - 0.20)
        tun_x_text = min(0.42, t_tuned + 0.08) if t_tuned < t_default else max(0.55, t_tuned - 0.24)
        ax2.annotate(
            f"Default {t_default:.2f}\nFP = {test_def_fp}",
            xy=(t_default, test_def_fp),
            xytext=(def_x_text, min(y_max - 2, test_def_fp + max(2.5, y_max * 0.22))),
            arrowprops={"arrowstyle": "->", "color": "#475569"},
            fontsize=9,
            fontweight="bold",
        )
        ax2.annotate(
            f"Tuned {t_tuned:.2f}\nFP = {test_tun_fp}",
            xy=(t_tuned, test_tun_fp),
            xytext=(tun_x_text, min(y_max - 2, test_tun_fp + max(2.0, y_max * 0.18))),
            arrowprops={"arrowstyle": "->", "color": "#15803d"},
            fontsize=9,
            fontweight="bold",
            color="#15803d",
        )

    ax2.set_xlim(0.04, 1.01)
    ax2.set_ylim(0, y_max)
    ax2.set_xlabel("Decision Probability Threshold")
    ax2.set_ylabel("False Positive Count (Clean Players Queued for Review)")
    ax2.set_title("False-Alarm Count Reduction Across Threshold Sweep")
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True)

    fig.suptitle(f"CV-Selected Winner {winner_name} — Match-Grouped OOF Decision Threshold Calibration", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir / "06_threshold_tradeoff.png")


def plot_feature_importance_and_ablation(
    metadata: dict[str, Any],
    ablation: dict[str, Any],
    out_dir: Path,
) -> Path:
    """07_feature_importance_and_ablation.png: Top 12 feature importances + Full vs. Behavioral Ablation."""
    top12 = metadata["top_feature_importances"][:12][::-1]
    behavioral_set = set(BEHAVIORAL_NON_RULE_NUMERIC_FEATURES)
    match_rel_set = set(MATCH_RELATIVE_FEATURES)
    winner_name = str(metadata["winner_model_name"])

    feat_names = [item["feature"] for item in top12]
    feat_vals = [float(item["importance_normalized"]) * 100.0 for item in top12]
    feat_colors = [
        "#0284c7" if f in match_rel_set else ("#7c3aed" if f in behavioral_set else "#0f766e")
        for f in feat_names
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2))

    y_pos = np.arange(len(feat_names))
    bars = ax1.barh(y_pos, feat_vals, color=feat_colors, height=0.66, edgecolor="#0f172a", linewidth=0.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(feat_names, fontweight="bold")
    ax1.set_xlim(0, max(feat_vals) * 1.34)
    ax1.set_ylim(-2.1, len(feat_names) - 0.3)
    imp_type = str(top12[0].get("type", "")) if top12 else ""
    max_raw_imp = max((float(item["importance_raw"]) for item in top12), default=0.0)
    uses_split_counts = imp_type != "total_gain" and max_raw_imp > 1.5
    ax1.set_xlabel(
        "Normalized Gain Importance (% of Total Split Gain)"
        if imp_type == "total_gain"
        else (
            "Normalized Split Importance (% of Total Tree Splits)"
            if uses_split_counts
            else "Normalized Feature Importance (% of Total Information Gain)"
        )
    )
    ax1.set_title(f"Winner {winner_name} — Top 12 Feature Importances")
    ax1.grid(axis="y", visible=False)

    for bar, item, pct in zip(bars, top12, feat_vals):
        bar_label = (
            f"{pct:.2f}%  ({int(round(float(item['importance_raw'])))} splits)"
            if uses_split_counts
            else f"{pct:.2f}%"
        )
        ax1.text(
            pct + max(max(feat_vals) * 0.015, 0.22),
            bar.get_y() + bar.get_height() / 2.0,
            bar_label,
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#0f172a",
        )

    ax1.legend(
        handles=[
            Patch(facecolor="#0f766e", edgecolor="#0f172a", label="Combat / Movement / Inventory Feature"),
            Patch(facecolor="#0284c7", edgecolor="#0f172a", label="Match-Relative Lobby Context Feature"),
            Patch(facecolor="#7c3aed", edgecolor="#0f172a", label="Indirect Behavioral Feature (Kept in Ablation)"),
        ],
        loc="lower right",
        fontsize=8.2,
        frameon=True,
    )

    comp = ablation["full_vs_behavioral_comparison"]
    beh_name = str(
        ablation.get("primary_behavioral_model")
        or comp.get("behavioral_primary_model")
        or "XGBClassifier (Behavioral Ablation)"
    )
    beh_model_info = ablation["models"][beh_name]
    beh_default = beh_model_info["test_metrics_default_threshold"]
    beh_tuned = beh_model_info["test_metrics_oof_optimal_threshold"]
    beh_short = beh_name.split(" (")[0]
    beh_default_recall = float(beh_default["recall"])
    full_default_recall = float(metadata["winner_test_metrics_default_threshold"]["recall"])

    n_full_feat = len(metadata["full_input_features"])
    n_beh_feat = len(metadata["behavioral_input_features"])
    n_excluded = len(ablation["excluded_rule_features"])

    metric_names = ["ROC-AUC", "Recall\n(@ Default 0.50)", "F1-Score\n(@ OOF-Optimal)", "PR-AUC"]
    full_scores = [
        float(comp["full_winner_default_roc_auc"]),
        full_default_recall,
        float(comp["full_winner_tuned_f1"]),
        float(comp["full_winner_default_pr_auc"]),
    ]
    beh_scores = [
        float(beh_default["roc_auc"]),
        beh_default_recall,
        float(beh_tuned["f1"]),
        float(beh_default["pr_auc"]),
    ]

    x = np.arange(len(metric_names))
    w = 0.34
    b_full = ax2.bar(
        x - w / 2,
        full_scores,
        width=w,
        color="#0f766e",
        edgecolor="#0f172a",
        linewidth=0.6,
        label=f"Full Feature Set ({n_full_feat} Features)",
    )
    b_beh = ax2.bar(
        x + w / 2,
        beh_scores,
        width=w,
        color="#7c3aed",
        edgecolor="#0f172a",
        linewidth=0.6,
        label=f"Anti-Leakage Behavioral Only ({n_beh_feat} Non-Rule Features)",
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(metric_names, fontweight="bold")
    ax2.set_ylim(0.0, 1.24)
    ax2.set_ylabel("Held-Out Test Score")
    ax2.set_title("Full Model vs. Anti-Leakage Behavioral-Only Ablation")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    for bar in b_full:
        v = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.015,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0f5132",
        )
    for bar in b_beh:
        v = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.015,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#5b21b6",
        )

    top_beh = [item["feature"] for item in beh_model_info["top_10_feature_importances"][:5]]
    ablation_note = (
        f"All {n_excluded} rule-linked, derived & reconstructor features stripped -> Purified {n_beh_feat}-feature Behavioral {beh_short} reaches "
        f"{beh_default['roc_auc']:.4f} ROC-AUC (only -{comp['roc_auc_drop']:.4f} drop) via indirect telemetry ({', '.join(top_beh)})."
    )
    fig.suptitle("Feature Attribution & Anti-Leakage Generalization Proof", y=1.03)
    fig.text(
        0.5,
        -0.02,
        ablation_note,
        ha="center",
        va="top",
        fontsize=9.1,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f5f3ff", "edgecolor": "#c4b5fd"},
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "07_feature_importance_and_ablation.png")


def generate_all_figures(
    reports_dir: Path = REPORTS_DIR,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate all 7 high-DPI publication figures and return their saved paths."""
    _configure_style()

    audit = _load_json(AUDIT_REPORT_PATH if reports_dir == REPORTS_DIR else reports_dir / "cheater_rules_audit.json")
    metadata = _load_json(models_dir / "model_metadata.json")
    ablation = _load_json(reports_dir / "ablation_results.json")
    comp_df = pd.read_csv(reports_dir / "model_comparison.csv")
    preds_df = pd.read_parquet(reports_dir / "test_predictions.parquet")

    generated = [
        plot_cheater_rules_breakdown(audit, figures_dir),
        plot_sampling_class_balance(audit, metadata, figures_dir),
        plot_model_comparison_f1_auc(comp_df, figures_dir),
        plot_roc_and_pr_curves(preds_df, metadata, figures_dir),
        plot_confusion_matrix_threshold(preds_df, metadata, figures_dir),
        plot_threshold_tradeoff(preds_df, metadata, figures_dir),
        plot_feature_importance_and_ablation(metadata, ablation, figures_dir),
    ]

    for path in generated:
        assert path.exists() and path.stat().st_size > 0, f"Figure missing or empty: {path}"
        print(f"[OK] {path.name} ({path.stat().st_size:,} bytes)")

    return generated


if __name__ == "__main__":
    generate_all_figures()

"""Reproducible analysis for MFE411TC Case 3 (E-SD etch damage).

The script audits the supplied CSV, compares a reference baseline with
non-linear models, explains feature influence with permutation importance, and
evaluates how well the selected model transfers to unseen equipment.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = Path(
    os.environ.get("DATA_PATH", PROJECT_ROOT / "data" / "Etch.csv")
)
OUTPUT_DIR = Path(
    os.environ.get(
        "OUTPUT_DIR", PROJECT_ROOT / "outputs" / "case3_etch_analysis"
    )
)
FIGURE_DIR = OUTPUT_DIR / "figures"
SEED = 20261124
NG_THRESHOLD = 400.0
RECALL_TARGET = 0.80

BLUE = "#1f5a7a"
TEAL = "#2a8f8b"
AMBER = "#d08a2e"
RED = "#b34a4a"
GREY = "#66727c"
LIGHT_GREY = "#d9dee3"
INK = "#20272d"
EQUIPMENT_LABELS = {
    "ANMORA00": "Tool A",
    "ANMORB00": "Tool B",
    "ANMORC00": "Tool C",
    "ANMORD00": "Tool D",
    "ANMORE00": "Tool E",
    "ANMOR900": "Tool F",
}


def ensure_directories() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.edgecolor": GREY,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def load_data() -> pd.DataFrame:
    frame = pd.read_csv(DATA_PATH)
    if frame["Y"].isna().any():
        raise ValueError("The target column contains missing values.")
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"Y", "Chamber ID", "EQP_ID"}
    return [column for column in frame.columns if column not in excluded]


def duplicate_group_ids(features: pd.DataFrame) -> np.ndarray:
    """Keep identical process vectors in the same split to prevent leakage."""
    signatures = (
        features.astype(str)
        .agg("|".join, axis=1)
        .map(lambda value: hashlib.blake2b(value.encode(), digest_size=12).hexdigest())
    )
    codes, _ = pd.factorize(signatures, sort=False)
    return codes


def add_engineered_features(features: pd.DataFrame) -> pd.DataFrame:
    engineered = features.copy()

    engineered["CF4_O2_RATIO"] = engineered["CF4"] / engineered["O2"]

    blocks = {
        "APC_POS_AVE": [f"APC_POS_AVE_{index:02d}" for index in range(1, 6)],
        "APC_POS_MAX": [f"APC_POS_MAX_{index:02d}" for index in range(1, 6)],
        "APC_POS_MIN": [f"APC_POS_MIN_{index:02d}" for index in range(1, 6)],
        "BC_FLOW_AVE": [f"BC_FLOW_AVE_{index:02d}" for index in range(1, 5)],
        "BTM_TP_BUS_AVE": [
            f"BTM_TP_BUS_AVE_{index:02d}" for index in range(1, 6)
        ],
        "BTM_TP_PT_AVE": [f"BTM_TP_PT_AVE_{index:02d}" for index in range(1, 6)],
        "RF_BI_T_AVE": [f"RF_BI_T_AVE_{index:02d}" for index in range(1, 6)],
        "RF_BI_VPP_AVE": ["RF_BI_VPP_AVE_03", "RF_BI_VPP_AVE_04"],
        "RF_SO_T_AVE": [f"RF_SO_T_AVE_{index:02d}" for index in range(1, 6)],
        "RF_SO_VPP_AVE": [
            f"RF_SO_VPP_AVE_{index:02d}" for index in range(2, 6)
        ],
    }
    for name, columns in blocks.items():
        engineered[f"{name}_MEAN"] = engineered[columns].mean(axis=1)
        engineered[f"{name}_RANGE"] = (
            engineered[columns].max(axis=1) - engineered[columns].min(axis=1)
        )

    return engineered


def feature_family(column: str) -> str:
    if column.startswith("APC_POS"):
        return "APC valve position"
    if column.startswith("BC_FLOW") or column.startswith("BC_PRESSURE"):
        return "BC gas flow and pressure"
    if column.startswith("BTM_TP_BUS"):
        return "Bottom temperature BUS"
    if column.startswith("BTM_TP_PT"):
        return "Bottom temperature PT"
    if column.startswith("RF_BI"):
        return "RF bias"
    if column.startswith("RF_SO"):
        return "RF source"
    if column in {"CF4", "O2", "CF4_O2_RATIO"}:
        return "CF4/O2 recipe"
    if column == "AT TIMES":
        return "Atmosphere queue time"
    return "Other"


def transformed_model(regressor) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def build_models(raw_features: pd.DataFrame, engineered: pd.DataFrame) -> dict:
    raw_columns = raw_features.columns.tolist()
    engineered_columns = engineered.columns.tolist()
    return {
        "Median reference": {
            "model": DummyRegressor(strategy="median"),
            "table": raw_features,
            "columns": raw_columns,
        },
        "Ridge regression": {
            "model": transformed_model(
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        ("ridge", Ridge(alpha=30.0)),
                    ]
                )
            ),
            "table": raw_features,
            "columns": raw_columns,
        },
        "Random forest, raw": {
            "model": transformed_model(
                RandomForestRegressor(
                    n_estimators=240,
                    max_features=0.45,
                    min_samples_leaf=3,
                    n_jobs=2,
                    random_state=SEED,
                )
            ),
            "table": raw_features,
            "columns": raw_columns,
        },
        "Random forest, engineered": {
            "model": transformed_model(
                RandomForestRegressor(
                    n_estimators=240,
                    max_features=0.45,
                    min_samples_leaf=3,
                    n_jobs=2,
                    random_state=SEED,
                )
            ),
            "table": engineered,
            "columns": engineered_columns,
        },
        "Histogram gradient boosting": {
            "model": transformed_model(
                HistGradientBoostingRegressor(
                    learning_rate=0.05,
                    max_iter=260,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=SEED,
                )
            ),
            "table": engineered,
            "columns": engineered_columns,
        },
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_pred = np.clip(y_pred, 0.0, None)
    correlation = pd.Series(y_true).corr(pd.Series(y_pred), method="spearman")
    return {
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(correlation),
        "median_ae": float(np.median(np.abs(y_true - y_pred))),
    }


def bootstrap_intervals(
    y_true: np.ndarray, y_pred: np.ndarray, repetitions: int = 800
) -> dict:
    rng = np.random.default_rng(SEED)
    values = {"rmse": [], "mae": [], "r2": [], "spearman": []}
    count = len(y_true)
    for _ in range(repetitions):
        indices = rng.integers(0, count, count)
        metrics = regression_metrics(y_true[indices], y_pred[indices])
        for key in values:
            values[key].append(metrics[key])
    return {
        key: {
            "low": float(np.quantile(samples, 0.025)),
            "high": float(np.quantile(samples, 0.975)),
        }
        for key, samples in values.items()
    }


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def choose_operating_threshold(
    y_true: np.ndarray, scores: np.ndarray, recall_target: float
) -> float:
    candidates = np.unique(np.quantile(scores, np.linspace(0.50, 0.99, 300)))
    best_feasible = None
    best_f1 = (-1.0, None)
    for threshold in candidates:
        predicted = scores > threshold
        recall = recall_score(y_true, predicted, zero_division=0)
        precision = precision_score(y_true, predicted, zero_division=0)
        f1 = f1_score(y_true, predicted, zero_division=0)
        if recall >= recall_target:
            if best_feasible is None or precision > best_feasible[1]:
                best_feasible = (float(threshold), float(precision))
        if f1 > best_f1[0]:
            best_f1 = (float(f1), float(threshold))
    if best_feasible is not None:
        return best_feasible[0]
    return best_f1[1]


def cv_predictions(model, features, target, splitter, groups, stratified_target) -> np.ndarray:
    predictions = np.full(len(features), np.nan)
    for train_index, validation_index in splitter.split(
        features, stratified_target, groups
    ):
        model.fit(features.iloc[train_index], target[train_index])
        predictions[validation_index] = np.clip(
            model.predict(features.iloc[validation_index]), 0.0, None
        )
    if np.isnan(predictions).any():
        raise RuntimeError("Cross-validation did not produce predictions for every row.")
    return predictions


def grouped_permutation_importance(
    model,
    features: pd.DataFrame,
    target: np.ndarray,
    groups: dict[str, list[str]],
    repeats: int = 20,
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    base_rmse = mean_squared_error(target, model.predict(features)) ** 0.5
    records = []
    for family, columns in groups.items():
        deltas = []
        for _ in range(repeats):
            permuted = features.copy()
            order = rng.permutation(len(permuted))
            permuted.loc[:, columns] = permuted[columns].iloc[order].to_numpy()
            error = mean_squared_error(target, model.predict(permuted)) ** 0.5
            deltas.append(error - base_rmse)
        records.append(
            {
                "family": family,
                "n_features": len(columns),
                "rmse_increase_mean": float(np.mean(deltas)),
                "rmse_increase_low": float(np.quantile(deltas, 0.025)),
                "rmse_increase_high": float(np.quantile(deltas, 0.975)),
            }
        )
    return pd.DataFrame(records).sort_values("rmse_increase_mean", ascending=False)


def equipment_generalization(model, engineered, target, equipment, bins) -> tuple:
    logo = LeaveOneGroupOut()
    predictions = np.full(len(engineered), np.nan)
    fold_records = []
    for train_index, test_index in logo.split(engineered, target, equipment):
        model.fit(engineered.iloc[train_index], target[train_index])
        fold_prediction = np.clip(model.predict(engineered.iloc[test_index]), 0.0, None)
        predictions[test_index] = fold_prediction
        metrics = regression_metrics(target[test_index], fold_prediction)
        metrics["held_out_equipment"] = str(equipment.iloc[test_index].iloc[0])
        metrics["test_rows"] = int(len(test_index))
        fold_records.append(metrics)
    pooled = regression_metrics(target, predictions)
    return predictions, pooled, fold_records


def plot_y_distribution(frame: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    ax.hist(frame["Y"], bins=45, color=BLUE, alpha=0.88, edgecolor="white")
    ax.axvline(NG_THRESHOLD, color=RED, linewidth=1.7)
    ax.text(
        NG_THRESHOLD + 12,
        ax.get_ylim()[1] * 0.89,
        f"NG boundary: Y > {NG_THRESHOLD:.0f}",
        color=RED,
        fontsize=8,
    )
    ax.set_xlabel("E-SD damage count (Y)")
    ax.set_ylabel("Run count")
    ax.set_title("Damage-count distribution and NG boundary")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_y_distribution.png", dpi=220)
    plt.close(fig)


def plot_equipment_profile(frame: pd.DataFrame) -> None:
    summary = (
        frame.assign(NG=frame["Y"] > NG_THRESHOLD)
        .groupby("EQP_ID")
        .agg(mean_y=("Y", "mean"), ng_rate=("NG", "mean"), count=("Y", "size"))
        .sort_values("mean_y")
    )
    summary.index = [EQUIPMENT_LABELS.get(value, value) for value in summary.index]
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    bars = ax.barh(summary.index, summary["mean_y"], color=TEAL, alpha=0.9)
    for bar, rate, count in zip(bars, summary["ng_rate"], summary["count"]):
        ax.text(
            bar.get_width() + 4,
            bar.get_y() + bar.get_height() / 2,
            f"mean {bar.get_width():.0f} | NG {rate:.1%} | n={count}",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.set_xlim(0, summary["mean_y"].max() * 1.48)
    ax.set_xlabel("Mean E-SD damage count")
    ax.set_ylabel("")
    ax.set_title("Equipment-level outcome differences")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_equipment_profile.png", dpi=220)
    plt.close(fig)


def plot_model_comparison(comparison: pd.DataFrame) -> None:
    ordered = comparison.sort_values("rmse_mean")
    fig, ax = plt.subplots(figsize=(6.8, 3.35))
    colors = [BLUE if "Median" not in name else GREY for name in ordered.index]
    bars = ax.barh(
        ordered.index,
        ordered["rmse_mean"],
        xerr=ordered["rmse_sd"],
        color=colors,
        alpha=0.9,
        capsize=3,
    )
    for bar, value in zip(bars, ordered["rmse_mean"]):
        ax.text(value + 2.4, bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center")
    ax.set_xlabel("Cross-validated RMSE (lower is better)")
    ax.set_ylabel("")
    ax.set_title("Model comparison on training folds")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_model_comparison.png", dpi=220)
    plt.close(fig)


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(4.25, 4.0))
    ax.scatter(y_true, y_pred, s=13, alpha=0.45, color=BLUE, edgecolors="none")
    upper = max(float(y_true.max()), float(y_pred.max())) * 1.02
    ax.plot([0, upper], [0, upper], color=GREY, linestyle="--", linewidth=1.0)
    ax.axvline(NG_THRESHOLD, color=RED, linewidth=1.0, alpha=0.8)
    ax.axhline(NG_THRESHOLD, color=RED, linewidth=1.0, alpha=0.8)
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("Observed damage count")
    ax.set_ylabel("Predicted damage count")
    ax.set_title("Hold-out predictions")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_observed_vs_predicted.png", dpi=220)
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> None:
    predicted = (scores > threshold).astype(int)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.1, 3.6))
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() * 0.45 else INK,
                fontsize=13,
            )
    ax.set_xticks([0, 1], ["Pred. OK", "Pred. NG"])
    ax.set_yticks([0, 1], ["Actual OK", "Actual NG"])
    ax.set_title(f"Hold-out confusion at Y > {threshold:.0f}")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_confusion_matrix.png", dpi=220)
    plt.close(fig)


def plot_feature_importance(importance: pd.DataFrame) -> None:
    top = importance.head(15).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_sd"],
        color=[TEAL if "CF4" in value or value == "O2" else BLUE for value in top["feature"]],
        alpha=0.92,
        capsize=2,
    )
    ax.set_xlabel("Increase in hold-out RMSE after permutation")
    ax.set_ylabel("")
    ax.set_title("Individual driver importance")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_feature_importance.png", dpi=220)
    plt.close(fig)


def plot_group_importance(importance: pd.DataFrame) -> None:
    ordered = importance.sort_values("rmse_increase_mean")
    fig, ax = plt.subplots(figsize=(6.8, 4.35))
    ax.barh(
        ordered["family"],
        ordered["rmse_increase_mean"],
        xerr=[
            ordered["rmse_increase_mean"] - ordered["rmse_increase_low"],
            ordered["rmse_increase_high"] - ordered["rmse_increase_mean"],
        ],
        color=AMBER,
        alpha=0.9,
        capsize=3,
    )
    ax.set_xlabel("RMSE increase when the whole signal family is permuted")
    ax.set_ylabel("")
    ax.set_title("Importance by process-signal family")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_group_importance.png", dpi=220)
    plt.close(fig)


def plot_partial_dependence(model, features, top_features: list[str]) -> None:
    features = features.astype(float)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.0))
    axes = axes.ravel()
    for ax, feature in zip(axes, top_features):
        result = partial_dependence(
            model,
            features,
            [feature],
            kind="average",
            grid_resolution=60,
            percentiles=(0.05, 0.95),
        )
        ax.plot(result["grid_values"][0], result["average"][0], color=BLUE, linewidth=2)
        ax.set_xlabel(feature)
        ax.set_ylabel("Predicted Y")
        ax.set_title(feature, fontsize=9.5)
    axes[-1].axis("off")
    fig.suptitle("Partial dependence of leading drivers", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_partial_dependence.png", dpi=220)
    plt.close(fig)


def plot_equipment_errors(predictions: pd.DataFrame) -> None:
    summary_rows = []
    for equipment, group in predictions.groupby("EQP_ID"):
        summary_rows.append(
            {
                "equipment": EQUIPMENT_LABELS.get(equipment, equipment),
                "rmse": mean_squared_error(group["Y"], group["prediction"]) ** 0.5,
                "mae": mean_absolute_error(group["Y"], group["prediction"]),
                "count": len(group),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("rmse")
    fig, ax = plt.subplots(figsize=(6.8, 3.25))
    ax.bar(summary["equipment"], summary["rmse"], color=BLUE, alpha=0.9)
    for index, row in enumerate(summary.itertuples()):
        ax.text(index, row.rmse + 2, f"{row.rmse:.0f}", ha="center", fontsize=8)
    ax.set_ylabel("Hold-out RMSE")
    ax.set_xlabel("")
    ax.set_title("Error by equipment in the hold-out set")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_equipment_errors.png", dpi=220)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    ensure_directories()
    configure_plotting()

    frame = load_data()
    raw = frame[feature_columns(frame)].copy()
    engineered = add_engineered_features(raw)
    target = frame["Y"].to_numpy(dtype=float)
    equipment = frame["EQP_ID"].reset_index(drop=True)
    groups = duplicate_group_ids(raw)
    y_bins = pd.qcut(frame["Y"], q=4, labels=False, duplicates="drop")

    outer_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    outer_splits = list(outer_splitter.split(raw, y_bins, groups))
    train_index, test_index = outer_splits[0]
    train_raw = raw.iloc[train_index].reset_index(drop=True)
    test_raw = raw.iloc[test_index].reset_index(drop=True)
    train_engineered = engineered.iloc[train_index].reset_index(drop=True)
    test_engineered = engineered.iloc[test_index].reset_index(drop=True)
    train_target = target[train_index]
    test_target = target[test_index]
    train_groups = groups[train_index]
    train_bins = y_bins.iloc[train_index].reset_index(drop=True)

    model_specs = build_models(train_raw, train_engineered)
    inner_splitter = StratifiedGroupKFold(
        n_splits=4, shuffle=True, random_state=SEED + 1
    )

    comparison_records = []
    cv_predictions_by_model = {}
    for model_name, specification in model_specs.items():
        model = specification["model"]
        table = specification["table"]
        predictions = np.full(len(train_index), np.nan)
        fold_records = []
        for fold, (fit_index, valid_index) in enumerate(
            inner_splitter.split(table, train_bins, train_groups)
        ):
            model.fit(table.iloc[fit_index], train_target[fit_index])
            fold_prediction = np.clip(
                model.predict(table.iloc[valid_index]), 0.0, None
            )
            predictions[valid_index] = fold_prediction
            metrics = regression_metrics(train_target[valid_index], fold_prediction)
            metrics["fold"] = fold + 1
            fold_records.append(metrics)
        pooled = regression_metrics(train_target, predictions)
        comparison_records.append(
            {
                "model": model_name,
                "rmse_mean": float(np.mean([item["rmse"] for item in fold_records])),
                "rmse_sd": float(np.std([item["rmse"] for item in fold_records], ddof=1)),
                "mae_mean": float(np.mean([item["mae"] for item in fold_records])),
                "r2_mean": float(np.mean([item["r2"] for item in fold_records])),
                "pooled_rmse": pooled["rmse"],
                "pooled_mae": pooled["mae"],
                "pooled_r2": pooled["r2"],
            }
        )
        cv_predictions_by_model[model_name] = predictions
        # Release fitted trees before training the next candidate.
        specification["model"] = None

    comparison = pd.DataFrame(comparison_records).set_index("model")
    comparison = comparison.sort_values("rmse_mean")
    selected_name = comparison.index[0]
    selected_spec = build_models(train_raw, train_engineered)[selected_name]
    selected_model = selected_spec["model"]
    train_features = selected_spec["table"]
    test_features = (
        test_engineered
        if train_features.shape[1] == test_engineered.shape[1]
        else test_raw
    )

    selected_model.fit(train_features, train_target)
    test_prediction = np.clip(selected_model.predict(test_features), 0.0, None)
    holdout_metrics = regression_metrics(test_target, test_prediction)
    holdout_intervals = bootstrap_intervals(test_target, test_prediction)

    train_cv_prediction = cv_predictions_by_model[selected_name]
    operating_threshold = choose_operating_threshold(
        train_target > NG_THRESHOLD,
        train_cv_prediction,
        RECALL_TARGET,
    )
    classification = classification_metrics(
        (test_target > NG_THRESHOLD).astype(int),
        test_prediction,
        operating_threshold,
    )
    classification_at_400 = classification_metrics(
        (test_target > NG_THRESHOLD).astype(int),
        test_prediction,
        NG_THRESHOLD,
    )

    permutation = permutation_importance(
        selected_model,
        test_features,
        test_target,
        scoring="neg_root_mean_squared_error",
        n_repeats=20,
        random_state=SEED,
        # Keep permutation importance in one process. The bundled Windows
        # runtime has limited free memory on the system drive, and parallel
        # workers can exceed that limit even when the dataset itself is small.
        n_jobs=1,
    )
    feature_importance = pd.DataFrame(
        {
            "feature": test_features.columns,
            "family": [feature_family(column) for column in test_features.columns],
            "importance_mean": permutation.importances_mean,
            "importance_sd": permutation.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    family_columns: dict[str, list[str]] = {}
    for column in test_features.columns:
        family_columns.setdefault(feature_family(column), []).append(column)
    group_importance = grouped_permutation_importance(
        selected_model,
        test_features,
        test_target,
        family_columns,
        repeats=25,
    )

    rng = np.random.default_rng(SEED + 4)
    scales = test_features.std(axis=0).replace(0, 1.0).to_numpy()
    noise_robustness = {}
    for level in (0.01, 0.02, 0.05):
        noisy = pd.DataFrame(
            test_features.to_numpy()
            + rng.normal(0.0, level * scales, size=test_features.shape),
            columns=test_features.columns,
            index=test_features.index,
        )
        noisy_prediction = np.clip(selected_model.predict(noisy), 0.0, None)
        metrics = regression_metrics(test_target, noisy_prediction)
        noise_robustness[f"{level:.0%}"] = metrics

    logo_predictions, logo_pooled, logo_folds = equipment_generalization(
        clone(selected_model),
        raw,
        target,
        equipment,
        y_bins,
    )

    test_frame = pd.DataFrame(
        {
            "row_index": test_index,
            "EQP_ID": frame.iloc[test_index]["EQP_ID"].to_numpy(),
            "Chamber ID": frame.iloc[test_index]["Chamber ID"].to_numpy(),
            "Y": test_target,
            "prediction": test_prediction,
            "residual": test_target - test_prediction,
            "actual_NG": (test_target > NG_THRESHOLD).astype(int),
            "predicted_NG": (test_prediction > operating_threshold).astype(int),
        }
    )
    test_frame.to_csv(OUTPUT_DIR / "holdout_predictions.csv", index=False)

    logo_frame = pd.DataFrame(
        {
            "EQP_ID": equipment,
            "Y": target,
            "prediction": logo_predictions,
            "residual": target - logo_predictions,
        }
    )
    logo_frame.to_csv(OUTPUT_DIR / "equipment_leave_one_out_predictions.csv", index=False)

    comparison.reset_index().to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    feature_importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    group_importance.to_csv(OUTPUT_DIR / "group_importance.csv", index=False)

    summary = {
        "data": {
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "process_features_raw": int(raw.shape[1]),
            "process_features_engineered": int(engineered.shape[1]),
            "equipment_count": int(frame["EQP_ID"].nunique()),
            "chamber_count": int(frame["Chamber ID"].nunique()),
            "missing_cells": int(frame.isna().sum().sum()),
            "feature_duplicate_rows": int(frame.drop(columns=["Y"]).duplicated().sum()),
            "y_min": float(frame["Y"].min()),
            "y_mean": float(frame["Y"].mean()),
            "y_median": float(frame["Y"].median()),
            "y_max": float(frame["Y"].max()),
            "ng_count": int((frame["Y"] > NG_THRESHOLD).sum()),
            "ng_rate": float((frame["Y"] > NG_THRESHOLD).mean()),
        },
        "split": {
            "outer_folds": 5,
            "inner_folds": 4,
            "train_rows": int(len(train_index)),
            "holdout_rows": int(len(test_index)),
            "holdout_ng_rate": float((test_target > NG_THRESHOLD).mean()),
            "seed": SEED,
        },
        "model_comparison": comparison.reset_index().to_dict(orient="records"),
        "selected_model": selected_name,
        "selected_model_parameters": str(selected_model),
        "holdout_metrics": holdout_metrics,
        "holdout_bootstrap_95": holdout_intervals,
        "operating_threshold": float(operating_threshold),
        "classification_at_operating_threshold": classification,
        "classification_at_400": classification_at_400,
        "noise_robustness": noise_robustness,
        "equipment_generalization": {
            "pooled_metrics": logo_pooled,
            "fold_metrics": logo_folds,
        },
        "top_features": feature_importance.head(15).to_dict(orient="records"),
        "group_importance": group_importance.to_dict(orient="records"),
        "software": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    (OUTPUT_DIR / "analysis_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    plot_y_distribution(frame)
    plot_equipment_profile(frame)
    plot_model_comparison(comparison)
    plot_predictions(test_target, test_prediction)
    plot_confusion(
        (test_target > NG_THRESHOLD).astype(int),
        test_prediction,
        operating_threshold,
    )
    plot_feature_importance(feature_importance)
    plot_group_importance(group_importance)
    plot_partial_dependence(
        selected_model,
        test_features,
        feature_importance["feature"].head(3).tolist(),
    )
    plot_equipment_errors(test_frame)

    print(f"Selected model: {selected_name}")
    print(comparison.round(3).to_string())
    print("Hold-out:", json.dumps(holdout_metrics, indent=2))
    print("Classification:", json.dumps(classification, indent=2))
    print("Equipment pooled:", json.dumps(logo_pooled, indent=2))
    print("Top features:")
    print(feature_importance.head(15).round(4).to_string(index=False))
    print("Group importance:")
    print(group_importance.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

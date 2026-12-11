#!/usr/bin/env python3
"""Reproducible factor analysis for MFE411TC Case 2 Production Cut.

The script treats the binary target Y as a production outcome and ranks the
process variables by predictive association. It compares a prevalence
baseline, logistic regression, random forest, and gradient boosting. A grouped
holdout protects against tightly repeated records, while expanding-window
evaluation exposes sensitivity to drift across the file's row order.

Usage:
    python src/analysis.py --data data/Cut.csv --output-dir results

The raw dataset is intentionally not included in the source package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import seaborn as sns
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_SEED = 42
TARGET = "Y"
GROUP_SIZE = 10
GROUPED_SPLITS = 20
TIME_SPLITS = 5
BOOTSTRAP_ROUNDS = 2000


@dataclass(frozen=True)
class DataAudit:
    """Summary of the source and cleaned analysis table."""

    source_rows: int
    source_columns: int
    clean_rows: int
    feature_count: int
    missing_cells: int
    duplicate_rows_removed: int
    positive_count: int
    positive_rate: float
    constant_features: tuple[str, ...]
    file_sha256: str


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_clean(path: Path) -> tuple[pd.DataFrame, DataAudit]:
    """Validate the target, remove exact duplicates, and build the audit."""
    frame = pd.read_csv(path)
    if TARGET not in frame.columns:
        raise ValueError(f"Target column {TARGET!r} is missing.")
    if not set(frame[TARGET].dropna().unique()).issubset({0, 1}):
        raise ValueError("The target must be binary and encoded as 0 or 1.")

    source_rows, source_columns = frame.shape
    frame = frame.copy()
    frame["_source_row"] = np.arange(source_rows)
    frame["_record_group"] = frame["_source_row"] // GROUP_SIZE

    source_features = [
        column for column in frame.columns if not column.startswith("_")
    ]
    duplicate_count = int(frame.duplicated(source_features).sum())
    frame = frame.drop_duplicates(source_features).reset_index(drop=True)

    constants = tuple(
        column
        for column in frame.columns
        if not column.startswith("_") and frame[column].nunique(dropna=False) <= 1
    )
    audit = DataAudit(
        source_rows=source_rows,
        source_columns=source_columns,
        clean_rows=len(frame),
        feature_count=source_columns - 1 - len(constants),
        missing_cells=int(frame[source_features].isna().sum().sum()),
        duplicate_rows_removed=duplicate_count,
        positive_count=int(frame[TARGET].sum()),
        positive_rate=float(frame[TARGET].mean()),
        constant_features=constants,
        file_sha256=sha256_file(path),
    )
    return frame, audit


def feature_frame(frame: pd.DataFrame, audit: DataAudit) -> pd.DataFrame:
    """Return numeric predictors, excluding identifiers and constants."""
    drop_columns = [TARGET, "_source_row", "_record_group", *audit.constant_features]
    features = frame.drop(columns=drop_columns).select_dtypes(include=np.number)
    if features.columns.empty:
        raise ValueError("No numeric predictors remain after cleaning.")
    return features


def build_models() -> dict[str, Pipeline | DummyClassifier | RandomForestClassifier]:
    """Construct fixed, interpretable candidates without test-set tuning."""
    logistic = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=5000, random_state=RANDOM_SEED),
    )
    random_forest = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=10,
                    max_features="sqrt",
                    n_jobs=1,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    gradient_boosting = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    return {
        "Prevalence baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": logistic,
        "Random forest": random_forest,
        "Gradient boosting": gradient_boosting,
    }


def metric_bundle(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    """Calculate discrimination, calibration, and thresholded decision metrics."""
    prediction = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    eps = np.finfo(float).eps
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "average_precision": float(
            average_precision_score(y_true, probability)
        ),
        "brier_score": float(brier_score_loss(y_true, probability)),
        "accuracy": float((tp + tn) / max(tp + tn + fp + fn, 1)),
        "balanced_accuracy": float(
            0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
        ),
        "sensitivity": float(recall_score(y_true, prediction, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "false_negatives": float(fn),
        "false_positives": float(fp),
        "true_positives": float(tp),
        "true_negatives": float(tn),
        "log_loss_guard": float(eps),
    }


def mean_std_table(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Collapse repeated validation metrics into mean and standard deviation."""
    result: dict[str, dict[str, float]] = {}
    keys = [
        "roc_auc",
        "average_precision",
        "brier_score",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "precision",
    ]
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=float)
        result[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "median": float(np.median(values)),
        }
    return result


def run_grouped_validation(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
) -> tuple[
    dict[str, dict[str, dict[str, float]]],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    """Evaluate models over repeated group-aware holdouts."""
    y = target.to_numpy()
    splitter = GroupShuffleSplit(
        n_splits=GROUPED_SPLITS, test_size=0.2, random_state=RANDOM_SEED
    )
    rows: dict[str, list[dict[str, float]]] = {
        name: [] for name in build_models()
    }
    first_predictions: dict[str, np.ndarray] = {}
    first_indices: dict[str, Any] = {}

    for split_number, (train_index, test_index) in enumerate(
        splitter.split(features, y, groups=groups)
    ):
        for name, model in build_models().items():
            model.fit(features.iloc[train_index], y[train_index])
            probability = model.predict_proba(features.iloc[test_index])[:, 1]
            rows[name].append(metric_bundle(y[test_index], probability))
            if split_number == 0:
                first_predictions[name] = probability
                first_indices[name] = test_index

    summary = {name: mean_std_table(results) for name, results in rows.items()}
    holdout = {
        "train_indices": np.array([]),
        "test_indices": next(
            splitter.split(features, y, groups=groups)
        )[1],
        "y_true": y[first_indices["Logistic regression"]],
    }
    return summary, first_predictions, holdout


def run_time_stress(
    features: pd.DataFrame,
    target: pd.Series,
) -> dict[str, dict[str, float]]:
    """Use expanding row-order windows to expose drift-related degradation."""
    y = target.to_numpy()
    splitter = TimeSeriesSplit(n_splits=TIME_SPLITS)
    output: dict[str, dict[str, float]] = {}
    for name, model in build_models().items():
        fold_metrics: list[dict[str, float]] = []
        all_probability: list[np.ndarray] = []
        all_target: list[np.ndarray] = []
        for train_index, test_index in splitter.split(features):
            model.fit(features.iloc[train_index], y[train_index])
            probability = model.predict_proba(features.iloc[test_index])[:, 1]
            fold_metrics.append(metric_bundle(y[test_index], probability))
            all_probability.append(probability)
            all_target.append(y[test_index])
        combined = metric_bundle(
            np.concatenate(all_target), np.concatenate(all_probability)
        )
        auc_values = [row["roc_auc"] for row in fold_metrics]
        brier_values = [row["brier_score"] for row in fold_metrics]
        output[name] = {
            "pooled_roc_auc": combined["roc_auc"],
            "pooled_average_precision": combined["average_precision"],
            "pooled_brier_score": combined["brier_score"],
            "mean_fold_roc_auc": float(np.mean(auc_values)),
            "min_fold_roc_auc": float(np.min(auc_values)),
            "max_fold_roc_auc": float(np.max(auc_values)),
            "mean_fold_brier_score": float(np.mean(brier_values)),
        }
    return output


def bootstrap_metric_intervals(
    y_true: np.ndarray,
    probability: np.ndarray,
    rounds: int,
    rng: np.random.Generator,
) -> dict[str, list[float] | float]:
    """Estimate 95% intervals for the principal discrimination metrics."""
    point = metric_bundle(y_true, probability)
    values = {"roc_auc": [], "average_precision": [], "brier_score": []}
    n = len(y_true)
    for _ in range(rounds):
        indices = rng.integers(0, n, n)
        if len(np.unique(y_true[indices])) < 2:
            continue
        current = metric_bundle(y_true[indices], probability[indices])
        for key in values:
            values[key].append(current[key])
    return {
        key: {
            "point": point[key],
            "lower": float(np.quantile(sample, 0.025)),
            "upper": float(np.quantile(sample, 0.975)),
        }
        for key, sample in values.items()
    }


def univariate_associations(
    features: pd.DataFrame, target: pd.Series
) -> pd.DataFrame:
    """Rank features by univariate ROC AUC without fitting a model."""
    y = target.to_numpy()
    rows = []
    for column in features.columns:
        values = features[column].to_numpy()
        auc = roc_auc_score(y, values)
        rows.append(
            {
                "feature": column,
                "roc_auc": max(auc, 1.0 - auc),
                "direction": "higher values favour positive outcome"
                if auc >= 0.5
                else "lower values favour positive outcome",
                "spearman_with_row_order": float(
                    pd.Series(values).corr(
                        pd.Series(np.arange(len(values))), method="spearman"
                    )
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False)


def fit_final_logistic(
    features: pd.DataFrame, target: pd.Series
) -> tuple[Pipeline, pd.DataFrame]:
    """Fit the selected logistic model and extract standardised coefficients."""
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=5000, random_state=RANDOM_SEED),
    )
    model.fit(features, target)
    coefficients = model.named_steps["logisticregression"].coef_[0]
    table = pd.DataFrame(
        {
            "feature": features.columns,
            "coefficient_per_sd": coefficients,
            "odds_ratio_per_sd": np.exp(coefficients),
        }
    )
    table["absolute_coefficient"] = table["coefficient_per_sd"].abs()
    return model, table.sort_values("absolute_coefficient", ascending=False)


def candidate_rule(frame: pd.DataFrame) -> dict[str, float]:
    """Evaluate an exploratory two-counter warning rule in aggregate.

    The limits are intentionally rounded for a maintenance pilot. They are not
    presented as an already validated operational policy.
    """
    tft_limit = 55_000.0
    cf2_limit = 50_000.0
    rule = (
        (frame["Times of using TFT-B grinding disk"] > tft_limit)
        & (frame["Use times of CF2-B grinding disc"] > cf2_limit)
    ).astype(int)
    metrics = metric_bundle(frame[TARGET].to_numpy(), rule.to_numpy())
    return {
        "tft_b_limit": tft_limit,
        "cf2_b_limit": cf2_limit,
        "flagged_count": int(rule.sum()),
        "flagged_share": float(rule.mean()),
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "precision": metrics["precision"],
    }


def save_audit_and_associations(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    """Write aggregate data-quality and screening tables."""
    rows = []
    for column in features.columns:
        series = features[column]
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_count = int(
            ((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum()
        )
        rows.append(
            {
                "feature": column,
                "dtype": str(series.dtype),
                "unique_values": int(series.nunique()),
                "missing": int(series.isna().sum()),
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "median": float(series.median()),
                "max": float(series.max()),
                "iqr_outliers": outlier_count,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "data_audit.csv", index=False)
    return table


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return a Wilson score interval for a binomial proportion."""
    if total == 0:
        return np.nan, np.nan
    p = successes / total
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return centre - half, centre + half


def plot_target_drift(frame: pd.DataFrame, output_dir: Path) -> None:
    """Plot target prevalence by source-record windows."""
    plot_frame = frame.assign(block=frame["_source_row"] // 100)
    summary = (
        plot_frame.groupby("block")[TARGET]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(3.45, 2.45), dpi=300)
    sns.lineplot(
        data=summary,
        x="block",
        y="mean",
        marker="o",
        color="#1f4e79",
        linewidth=1.3,
        ax=ax,
    )
    ax.fill_between(
        summary["block"], 0, summary["mean"], color="#8fb8de", alpha=0.22
    )
    ax.set_xlabel("100-record block in source order")
    ax.set_ylabel("Positive target rate")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_target_drift.png", bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    """Plot ROC curves from the first group-aware holdout."""
    fig, ax = plt.subplots(figsize=(3.45, 2.85), dpi=300)
    palette = {
        "Prevalence baseline": "#777777",
        "Logistic regression": "#1f4e79",
        "Random forest": "#c55a11",
        "Gradient boosting": "#548235",
    }
    for name, probability in predictions.items():
        fpr, tpr, _ = roc_curve(y_true, probability)
        auc = roc_auc_score(y_true, probability)
        ax.plot(
            fpr,
            tpr,
            label=f"{name} ({auc:.3f})",
            color=palette[name],
            linewidth=1.3,
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#aaa", linewidth=1)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right", fontsize=6, frameon=False)
    ax.grid(alpha=0.2)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_roc.png", bbox_inches="tight")
    plt.close(fig)


def plot_importance(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    test_index: np.ndarray,
    output_dir: Path,
) -> pd.DataFrame:
    """Plot permutation importance for the selected model."""
    result = permutation_importance(
        model,
        features.iloc[test_index],
        target.to_numpy()[test_index],
        n_repeats=20,
        random_state=RANDOM_SEED,
        scoring="roc_auc",
        n_jobs=1,
    )
    table = pd.DataFrame(
        {
            "feature": features.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    top = table.head(10).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(3.45, 2.75), dpi=300)
    ax.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"],
        color="#1f4e79",
        alpha=0.88,
        error_kw={"ecolor": "#555", "linewidth": 0.7},
    )
    ax.set_xlabel("Drop in ROC AUC after permutation")
    ax.grid(axis="x", alpha=0.2)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_importance.png", bbox_inches="tight")
    plt.close(fig)
    return table


def plot_wear_risk(frame: pd.DataFrame, output_dir: Path) -> None:
    """Show positive-outcome rate by deciles of the two strongest counters."""
    columns = [
        "Times of using TFT-B grinding disk",
        "Use times of CF2-B grinding disc",
    ]
    fig, ax = plt.subplots(figsize=(3.45, 2.55), dpi=300)
    colors = ["#1f4e79", "#c55a11"]
    labels = ["TFT-B disk", "CF2-B disk"]
    for column, color, label in zip(columns, colors, labels):
        decile = pd.qcut(frame[column], 10, duplicates="drop")
        summary = frame.groupby(decile, observed=True)[TARGET].agg(
            ["count", "sum", "mean"]
        )
        summary["lower"], summary["upper"] = zip(
            *[
                wilson_interval(int(row["sum"]), int(row["count"]))
                for _, row in summary.iterrows()
            ]
        )
        x = np.arange(len(summary))
        ax.errorbar(
            x,
            summary["mean"],
            yerr=[
                summary["mean"] - summary["lower"],
                summary["upper"] - summary["mean"],
            ],
            marker="o",
            color=color,
            linewidth=1.2,
            capsize=2,
            label=label,
        )
    ax.set_xticks(np.arange(10))
    ax.set_xticklabels([str(i + 1) for i in range(10)])
    ax.set_xlabel("Usage-count decile")
    ax.set_ylabel("Positive target rate")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_wear_risk.png", bbox_inches="tight")
    plt.close(fig)


def save_holdout_confusion(
    y_true: np.ndarray, probability: np.ndarray, output_dir: Path
) -> None:
    """Save a compact confusion-matrix diagnostic for the selected model."""
    prediction = (probability >= 0.5).astype(int)
    fig, ax = plt.subplots(figsize=(3.0, 2.35), dpi=300)
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        prediction,
        display_labels=["0", "1"],
        colorbar=False,
        cmap="Blues",
        ax=ax,
    )
    ax.set_xlabel("Predicted target")
    ax.set_ylabel("Observed target")
    fig.tight_layout()
    fig.savefig(output_dir / "fig_confusion.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to Cut.csv")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--bootstrap-rounds", type=int, default=BOOTSTRAP_ROUNDS)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="white", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.2,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
        }
    )

    frame, audit = load_and_clean(Path(args.data))
    features = feature_frame(frame, audit)
    target = frame[TARGET]

    audit_table = save_audit_and_associations(frame, features, output_dir)
    associations = univariate_associations(features, target)
    associations.to_csv(output_dir / "univariate_associations.csv", index=False)

    grouped_summary, holdout_predictions, holdout = run_grouped_validation(
        features, target, frame["_record_group"]
    )
    time_summary = run_time_stress(features, target)

    rng = np.random.default_rng(args.seed)
    final_model, coefficients = fit_final_logistic(features, target)
    coefficients.to_csv(output_dir / "logistic_coefficients.csv", index=False)

    y_true = holdout["y_true"]
    selected_probability = holdout_predictions["Logistic regression"]
    metric_intervals = bootstrap_metric_intervals(
        y_true,
        selected_probability,
        args.bootstrap_rounds,
        rng,
    )
    importance = plot_importance(
        final_model,
        features,
        target,
        holdout["test_indices"],
        output_dir,
    )
    importance.to_csv(output_dir / "permutation_importance.csv", index=False)

    plot_target_drift(frame, output_dir)
    plot_roc_curves(y_true, holdout_predictions, output_dir)
    plot_wear_risk(frame, output_dir)
    save_holdout_confusion(y_true, selected_probability, output_dir)

    metrics = {
        "data_audit": audit.__dict__,
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "grouped_holdout": grouped_summary,
        "time_order_stress": time_summary,
        "selected_model_grouped_holdout_bootstrap_95ci": metric_intervals,
        "selected_model_grouped_holdout_confusion": {
            key: value
            for key, value in metric_bundle(
                y_true, selected_probability
            ).items()
            if key
            in {
                "true_negatives",
                "false_positives",
                "false_negatives",
                "true_positives",
            }
        },
        "candidate_two_counter_rule": candidate_rule(frame),
        "top_univariate_associations": associations.head(10).to_dict(
            orient="records"
        ),
        "top_logistic_coefficients": coefficients.head(10).to_dict(
            orient="records"
        ),
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print(f"Analysis completed: {output_dir}")
    print(f"Rows: {audit.clean_rows}; positive rate: {audit.positive_rate:.3f}")
    print(
        "Selected logistic grouped-holdout AUC: "
        f"{grouped_summary['Logistic regression']['roc_auc']['mean']:.3f}"
    )
    print(
        "Selected logistic row-order stress pooled AUC: "
        f"{time_summary['Logistic regression']['pooled_roc_auc']:.3f}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Analysis failed: {error}", file=sys.stderr)
        raise

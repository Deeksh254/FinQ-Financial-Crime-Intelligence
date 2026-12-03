"""Paired baseline/graph experiments, metrics, and SHAP reporting."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from finq.data import GRAPH_FEATURE_COLUMNS, NEIGHBOUR_FEATURE_COLUMNS

if TYPE_CHECKING:
    from sklearn.ensemble import RandomForestClassifier

METADATA_COLUMNS = {"tx_id", "label", "split", "community_id"}
SHAP_SAMPLE_SIZE = 500


def run_experiment(features: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Fit the same models on original and augmented features; evaluate once on future data."""
    from sklearn.metrics import average_precision_score, f1_score

    output_dir.mkdir(parents=True, exist_ok=True)
    original_columns = [
        column
        for column in features.columns
        if column not in METADATA_COLUMNS
        and column not in GRAPH_FEATURE_COLUMNS
        and column not in NEIGHBOUR_FEATURE_COLUMNS
    ]
    augmented_columns = original_columns + GRAPH_FEATURE_COLUMNS + NEIGHBOUR_FEATURE_COLUMNS
    absent_columns = set(augmented_columns) - set(features.columns)
    if absent_columns:
        raise ValueError(f"Experiment features are missing: {sorted(absent_columns)}")

    train = features.loc[(features["split"] == "train") & (features["label"] != "unknown")]
    validation = features.loc[
        (features["split"] == "validation") & (features["label"] != "unknown")
    ]
    test = features.loc[(features["split"] == "test") & (features["label"] != "unknown")]
    if train.empty or validation.empty or test.empty:
        raise ValueError("Train, validation, and test splits must each contain labelled rows.")

    y_train = train["label"].eq("illicit").astype(int).to_numpy()
    y_validation = validation["label"].eq("illicit").astype(int).to_numpy()
    y_test = test["label"].eq("illicit").astype(int).to_numpy()
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training data must include both illicit and licit examples.")
    if len(np.unique(y_test)) != 2:
        raise ValueError("The future test data must include both illicit and licit examples.")

    metric_rows: list[dict[str, object]] = []
    shap_model: RandomForestClassifier | None = None
    shap_columns: list[str] = []
    shap_test: pd.DataFrame | None = None
    for model_name, model_factory in _model_factories().items():
        for feature_set, columns in (
            ("original", original_columns),
            ("graph_augmented", augmented_columns),
        ):
            model = model_factory()
            x_train = _numeric_features(train, columns)
            x_validation = _numeric_features(validation, columns)
            x_test = _numeric_features(test, columns)
            model.fit(x_train, y_train)
            validation_scores = model.predict_proba(x_validation)[:, 1]
            threshold = _best_f1_threshold(y_validation, validation_scores)
            test_scores = model.predict_proba(x_test)[:, 1]
            metric_rows.append(
                {
                    "model": model_name,
                    "feature_set": feature_set,
                    "pr_auc_illicit": average_precision_score(y_test, test_scores),
                    "f1_illicit": f1_score(y_test, test_scores >= threshold, zero_division=0),
                    "threshold_from_validation": threshold,
                    "test_rows": len(test),
                    "test_illicit": int(y_test.sum()),
                }
            )
            if model_name == "random_forest" and feature_set == "graph_augmented":
                shap_model = model
                shap_columns = columns
                shap_test = x_test

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    if shap_model is None or shap_test is None:
        raise RuntimeError("The graph-augmented Random Forest needed for SHAP was not fitted.")
    shap_importance = _compute_shap_importance(shap_model, shap_test, shap_columns)
    shap_importance.to_csv(output_dir / "shap_importance.csv", index=False)
    _write_shap_plot(shap_importance, output_dir / "shap_summary.png")
    _write_report(features, metrics, shap_importance, output_dir / "results.md")
    return metrics


def _model_factories() -> dict[str, object]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2_000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
    }


def _numeric_features(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    numeric = frame[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Model features contain NaN or infinite values.")
    return numeric


def _best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    candidates = np.linspace(0.05, 0.95, 91)
    return float(
        max(
            candidates,
            key=lambda threshold: (
                f1_score(labels, scores >= threshold, zero_division=0),
                -abs(threshold - 0.5),
            ),
        )
    )


def _compute_shap_importance(
    model: RandomForestClassifier,
    test: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    import shap

    sample = test.sample(min(len(test), SHAP_SAMPLE_SIZE), random_state=42)
    values = shap.TreeExplainer(model).shap_values(sample)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    if values.ndim != 2 or values.shape[1] != len(columns):
        raise RuntimeError(f"Unexpected SHAP output shape: {values.shape}.")
    importance = pd.DataFrame(
        {"feature": columns, "mean_abs_shap": np.abs(values).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    return importance


def _write_shap_plot(importance: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    top = importance.head(20).sort_values("mean_abs_shap")
    figure, axis = plt.subplots(figsize=(9, 7))
    axis.barh(top["feature"], top["mean_abs_shap"], color="#176b87")
    axis.set_xlabel("Mean absolute SHAP value")
    axis.set_title("Graph-augmented Random Forest: feature importance")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_report(
    features: pd.DataFrame,
    metrics: pd.DataFrame,
    shap_importance: pd.DataFrame,
    path: Path,
) -> None:
    split_table = (
        features.groupby(["split", "time_step"], observed=True)
        .size()
        .groupby(level=0)
        .agg(["min", "max", "count"])
    )
    original = metrics.loc[metrics["feature_set"] == "original"].set_index("model")
    augmented = metrics.loc[metrics["feature_set"] == "graph_augmented"].set_index("model")
    lines = [
        "# FinQ temporal transaction experiment",
        "",
        "The test partition contains the latest time steps. Thresholds were selected on the "
        "validation partition; test labels were not used for model selection.",
        "",
        "## Temporal split",
        "",
        "| Split | Time steps | Rows per step (min–max) |",
        "|---|---:|---:|",
    ]
    split_steps = features.groupby("split")["time_step"].agg(["min", "max"])
    for split_name in ("train", "validation", "test"):
        if split_name in split_table.index:
            row = split_table.loc[split_name]
            span = split_steps.loc[split_name]
            lines.append(
                f"| {split_name} | {int(span['min'])}–{int(span['max'])} | "
                f"{int(row['min'])}–{int(row['max'])} |"
            )
    lines.extend(
        [
            "",
            "## Future test results",
            "",
            "| Model | Features | Illicit PR-AUC | Illicit F1 | Validation threshold |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in metrics.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.feature_set} | {row.pr_auc_illicit:.4f} | "
            f"{row.f1_illicit:.4f} | {row.threshold_from_validation:.2f} |"
        )
    lines.extend(["", "## Change from graph features", ""])
    for model in original.index:
        pr_delta = augmented.loc[model, "pr_auc_illicit"] - original.loc[model, "pr_auc_illicit"]
        f1_delta = augmented.loc[model, "f1_illicit"] - original.loc[model, "f1_illicit"]
        lines.append(
            f"- **{model}:** PR-AUC {pr_delta:+.4f}; illicit F1 {f1_delta:+.4f}."
        )
    lines.extend(
        [
            "",
            "## SHAP feature importance",
            "",
            "| Rank | Feature | Mean absolute SHAP |",
            "|---:|---|---:|",
        ]
    )
    for rank, row in enumerate(shap_importance.head(15).itertuples(index=False), start=1):
        lines.append(f"| {rank} | {row.feature} | {row.mean_abs_shap:.6f} |")
    lines.extend(
        [
            "",
            "The SHAP values explain the graph-augmented Random Forest on a deterministic "
            "sample of future test rows. They describe model attribution, not causal effects.",
            "",
            "## Neo4j evidence",
            "",
            "Capture Neo4j Browser screenshots after loading the graph. Use the queries in "
            "`cypher/inspect_graph.cypher` and save genuine captures under `screenshots/`.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")

"""Elliptic data loading, temporal splitting, and label-neighbour features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

GRAPH_FEATURE_COLUMNS = [
    "pagerank",
    "community_size",
    "degree",
]
NEIGHBOUR_FEATURE_COLUMNS = [
    "train_neighbor_count",
    "train_illicit_neighbors",
    "train_illicit_neighbor_rate",
]
LABEL_MAP = {
    "1": "illicit",
    "2": "licit",
    "illicit": "illicit",
    "licit": "licit",
    "unknown": "unknown",
}


def load_elliptic_dataset(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the three canonical Elliptic CSV files and validate their keys."""
    feature_path = data_dir / "elliptic_txs_features.csv"
    edge_path = data_dir / "elliptic_txs_edgelist.csv"
    class_path = data_dir / "elliptic_txs_classes.csv"
    for path in (feature_path, edge_path, class_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required Elliptic input not found: {path}")

    raw_features = pd.read_csv(feature_path, header=None, dtype={0: str})
    if raw_features.shape[1] < 3:
        raise ValueError("The feature CSV must contain tx_id, time_step, and features.")
    feature_columns = [f"feature_{index}" for index in range(1, raw_features.shape[1] - 1)]
    raw_features.columns = ["tx_id", "time_step", *feature_columns]
    raw_features["tx_id"] = raw_features["tx_id"].astype(str)
    raw_features["time_step"] = pd.to_numeric(raw_features["time_step"], errors="raise").astype(int)
    raw_features[feature_columns] = raw_features[feature_columns].apply(
        pd.to_numeric, errors="raise"
    )
    if raw_features["tx_id"].duplicated().any():
        raise ValueError("The feature CSV contains duplicate transaction IDs.")

    classes = pd.read_csv(class_path, dtype=str)
    if not {"txId", "class"}.issubset(classes.columns):
        raise ValueError("The classes CSV must have 'txId' and 'class' columns.")
    classes = classes.rename(columns={"txId": "tx_id", "class": "label"})
    classes["tx_id"] = classes["tx_id"].astype(str)
    normalized_labels = classes["label"].str.strip().str.lower()
    unknown_labels = sorted(set(normalized_labels) - LABEL_MAP.keys())
    if unknown_labels:
        raise ValueError(f"Unsupported class labels: {unknown_labels}")
    classes["label"] = normalized_labels.map(LABEL_MAP)
    if classes["tx_id"].duplicated().any():
        raise ValueError("The classes CSV contains duplicate transaction IDs.")

    features = raw_features.merge(classes, on="tx_id", how="left", validate="one_to_one")
    if features["label"].isna().any():
        raise ValueError("Some transaction feature rows have no matching class row.")

    edges = pd.read_csv(edge_path, dtype=str)
    if not {"txId1", "txId2"}.issubset(edges.columns):
        raise ValueError("The edge CSV must have 'txId1' and 'txId2' columns.")
    edges = edges[["txId1", "txId2"]].rename(columns={"txId1": "source", "txId2": "target"})
    if edges.isna().any().any():
        raise ValueError("The edge CSV contains missing transaction IDs.")
    known_ids = set(features["tx_id"])
    missing_ids = (set(edges["source"]) | set(edges["target"])) - known_ids
    if missing_ids:
        raise ValueError(f"The edge CSV references {len(missing_ids)} unknown transaction IDs.")
    return features, edges.drop_duplicates().reset_index(drop=True)


def assign_temporal_splits(
    features: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> pd.DataFrame:
    """Assign whole, chronologically ordered time steps to train/validation/test."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between zero and one.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Training and validation fractions must leave room for a test set.")
    steps = np.sort(features["time_step"].unique())
    if len(steps) < 3:
        raise ValueError("At least three unique time steps are needed for a temporal split.")

    train_count = max(1, int(len(steps) * train_fraction))
    validation_count = max(1, int(len(steps) * validation_fraction))
    while train_count + validation_count >= len(steps):
        if train_count > 1:
            train_count -= 1
        else:
            validation_count -= 1

    train_steps = set(steps[:train_count])
    validation_steps = set(steps[train_count : train_count + validation_count])
    assigned = features.copy()
    assigned["split"] = np.select(
        [
            assigned["time_step"].isin(train_steps),
            assigned["time_step"].isin(validation_steps),
        ],
        ["train", "validation"],
        default="test",
    )
    return assigned


def add_training_neighbour_features(
    features: pd.DataFrame,
    edges: pd.DataFrame,
) -> pd.DataFrame:
    """Add undirected neighbour-label aggregates from strictly earlier train steps only."""
    training = features.loc[
        (features["split"] == "train") & (features["label"] != "unknown"),
        ["tx_id", "time_step", "label"],
    ]
    train_labels = training.set_index("tx_id")["label"].to_dict()
    train_steps = training.set_index("tx_id")["time_step"].to_dict()

    neighbours: dict[str, set[str]] = {}
    for source, target in edges[["source", "target"]].itertuples(index=False, name=None):
        if source == target:
            continue
        neighbours.setdefault(source, set()).add(target)
        neighbours.setdefault(target, set()).add(source)

    output: dict[str, tuple[int, int, float]] = {}
    for tx_id, time_step in features[["tx_id", "time_step"]].itertuples(
        index=False, name=None
    ):
        earlier_labels = [
            train_labels[neighbor]
            for neighbor in neighbours.get(tx_id, ())
            if neighbor in train_labels and train_steps[neighbor] < time_step
        ]
        count = len(earlier_labels)
        illicit_count = sum(label == "illicit" for label in earlier_labels)
        output[tx_id] = (
            count,
            illicit_count,
            illicit_count / count if count else 0.0,
        )

    augmented = features.copy()
    neighbour_frame = pd.DataFrame.from_dict(
        output,
        orient="index",
        columns=NEIGHBOUR_FEATURE_COLUMNS,
    )
    neighbour_frame.index.name = "tx_id"
    neighbour_frame = neighbour_frame.reset_index()
    return augmented.merge(neighbour_frame, on="tx_id", how="left", validate="one_to_one")

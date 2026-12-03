import pandas as pd
import pytest

from finq.data import (
    add_training_neighbour_features,
    assign_temporal_splits,
    load_elliptic_dataset,
)


def test_load_elliptic_csv_layout(tmp_path):
    pd.DataFrame(
        [
            ["tx-a", 1, 0.1, 0.2],
            ["tx-b", 2, 0.3, 0.4],
            ["tx-c", 3, 0.5, 0.6],
        ]
    ).to_csv(tmp_path / "elliptic_txs_features.csv", header=False, index=False)
    pd.DataFrame({"txId1": ["tx-a"], "txId2": ["tx-b"]}).to_csv(
        tmp_path / "elliptic_txs_edgelist.csv", index=False
    )
    pd.DataFrame(
        {"txId": ["tx-a", "tx-b", "tx-c"], "class": ["1", "2", "unknown"]}
    ).to_csv(tmp_path / "elliptic_txs_classes.csv", index=False)

    features, edges = load_elliptic_dataset(tmp_path)

    assert features[["tx_id", "time_step", "label"]].to_dict("records") == [
        {"tx_id": "tx-a", "time_step": 1, "label": "illicit"},
        {"tx_id": "tx-b", "time_step": 2, "label": "licit"},
        {"tx_id": "tx-c", "time_step": 3, "label": "unknown"},
    ]
    assert edges.to_dict("records") == [{"source": "tx-a", "target": "tx-b"}]


def test_temporal_split_keeps_time_steps_whole_and_test_in_future():
    features = pd.DataFrame(
        {
            "tx_id": [f"tx-{step}" for step in range(10)],
            "time_step": list(range(10)),
            "label": ["licit"] * 10,
        }
    )

    split = assign_temporal_splits(features)
    max_train = split.loc[split["split"] == "train", "time_step"].max()
    min_validation = split.loc[split["split"] == "validation", "time_step"].min()
    max_validation = split.loc[split["split"] == "validation", "time_step"].max()
    min_test = split.loc[split["split"] == "test", "time_step"].min()

    assert max_train < min_validation
    assert max_validation < min_test
    assert split.groupby("time_step")["split"].nunique().max() == 1


def test_neighbour_labels_use_only_strictly_earlier_training_steps():
    features = pd.DataFrame(
        {
            "tx_id": ["old-illicit", "same-step-licit", "future-test"],
            "time_step": [1, 2, 3],
            "label": ["illicit", "licit", "unknown"],
            "split": ["train", "train", "test"],
        }
    )
    edges = pd.DataFrame(
        {
            "source": ["old-illicit", "same-step-licit"],
            "target": ["same-step-licit", "future-test"],
        }
    )

    enriched = add_training_neighbour_features(features, edges).set_index("tx_id")

    assert enriched.loc["same-step-licit", "train_neighbor_count"] == 1
    assert enriched.loc["same-step-licit", "train_illicit_neighbor_rate"] == 1.0
    assert enriched.loc["future-test", "train_neighbor_count"] == 1
    assert enriched.loc["future-test", "train_illicit_neighbor_rate"] == 0.0
    assert enriched.loc["old-illicit", "train_neighbor_count"] == 0


def test_temporal_split_rejects_too_few_time_steps():
    features = pd.DataFrame(
        {"tx_id": ["a", "b"], "time_step": [1, 2], "label": ["licit", "illicit"]}
    )
    with pytest.raises(ValueError, match="At least three unique time steps"):
        assign_temporal_splits(features)

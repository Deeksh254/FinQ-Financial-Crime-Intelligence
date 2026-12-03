"""Command-line entry point for the complete temporal graph experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from finq.data import add_training_neighbour_features, assign_temporal_splits, load_elliptic_dataset
from finq.experiment import run_experiment
from finq.graph import Neo4jGraphStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinQ's temporal graph experiment.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    features, edges = load_elliptic_dataset(args.data_dir)
    features = assign_temporal_splits(features)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    features[["tx_id", "time_step", "label", "split"]].to_csv(
        args.output_dir / "temporal_assignments.csv", index=False
    )

    with Neo4jGraphStore() as graph:
        graph.load_graph(features, edges)
        graph_features = graph.structural_features(features["time_step"].unique().tolist())
    graph_features.to_csv(args.output_dir / "graph_features.csv", index=False)

    combined = features.merge(graph_features, on="tx_id", how="left", validate="one_to_one")
    missing_graph = combined[["pagerank", "community_size", "degree"]].isna().any(axis=1)
    if missing_graph.any():
        raise RuntimeError(
            f"Neo4j graph features are missing for {int(missing_graph.sum())} transactions."
        )
    combined = add_training_neighbour_features(combined, edges)
    combined.to_csv(args.output_dir / "model_features.csv", index=False)

    metrics = run_experiment(combined, args.output_dir)
    print(metrics.to_string(index=False))
    print(f"Experiment artifacts written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

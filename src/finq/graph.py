"""Neo4j graph loading and time-respecting GDS structural features."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator

import pandas as pd
from neo4j import GraphDatabase

from finq.data import GRAPH_FEATURE_COLUMNS


class Neo4jGraphStore:
    """Load the transaction graph and extract snapshot features using Neo4j GDS."""

    def __init__(self) -> None:
        password = os.environ.get("NEO4J_PASSWORD")
        if not password:
            raise RuntimeError("Set NEO4J_PASSWORD before connecting to Neo4j.")
        self._driver = GraphDatabase.driver(
            os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            auth=(os.environ.get("NEO4J_USER", "neo4j"), password),
        )
        self._dataset_id: str | None = None

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> Neo4jGraphStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def load_graph(
        self,
        features: pd.DataFrame,
        edges: pd.DataFrame,
        batch_size: int = 5_000,
    ) -> None:
        """Idempotently upsert nodes and transfer edges without clearing the database."""
        self._driver.verify_connectivity()
        node_material = "\n".join(
            f"{tx_id}:{time_step}"
            for tx_id, time_step in sorted(
                features[["tx_id", "time_step"]].itertuples(index=False, name=None)
            )
        )
        edge_material = "\n".join(
            f"{source}:{target}"
            for source, target in sorted(edges[["source", "target"]].itertuples(index=False, name=None))
        )
        self._dataset_id = hashlib.sha256(
            f"{node_material}\n--edges--\n{edge_material}".encode("utf-8")
        ).hexdigest()[:20]
        with self._driver.session() as session:
            session.run(
                "CREATE CONSTRAINT transaction_dataset_id IF NOT EXISTS "
                "FOR (t:Transaction) REQUIRE (t.dataset_id, t.tx_id) IS UNIQUE"
            ).consume()
            training = features.loc[
                (features["split"] == "train") & (features["label"] != "unknown"),
                ["tx_id", "time_step", "label"],
            ].set_index("tx_id")
            node_rows = []
            for tx_id, time_step in features[["tx_id", "time_step"]].itertuples(
                index=False, name=None
            ):
                node_rows.append(
                    {
                        "tx_id": tx_id,
                        "dataset_id": self._dataset_id,
                        "time_step": int(time_step),
                        "training_label": training["label"].get(tx_id),
                    }
                )
            for batch in _batches(node_rows, batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MERGE (n:Transaction {dataset_id: row.dataset_id, tx_id: row.tx_id})
                    SET n.time_step = row.time_step,
                        n.training_label = row.training_label
                    """,
                    rows=batch,
                ).consume()

            edge_rows = [
                {"source": source, "target": target, "dataset_id": self._dataset_id}
                for source, target in edges[["source", "target"]].itertuples(
                    index=False, name=None
                )
            ]
            for batch in _batches(edge_rows, batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (source:Transaction {dataset_id: row.dataset_id, tx_id: row.source})
                    MATCH (target:Transaction {dataset_id: row.dataset_id, tx_id: row.target})
                    MERGE (source)-[r:TRANSFER_TO {dataset_id: row.dataset_id}]->(target)
                    """,
                    rows=batch,
                ).consume()

    def structural_features(self, time_steps: list[int]) -> pd.DataFrame:
        """Compute each node's metrics using only its own and earlier time steps."""
        if self._dataset_id is None:
            raise RuntimeError("Load a dataset into Neo4j before extracting graph features.")
        result_rows: list[dict[str, object]] = []
        with self._driver.session() as session:
            for cutoff in sorted(set(time_steps)):
                graph_name = f"finq_snapshot_{int(cutoff)}"
                created = False
                try:
                    session.run(
                        """
                        MATCH (source:Transaction)
                        WHERE source.dataset_id = $dataset_id AND source.time_step <= $cutoff
                        OPTIONAL MATCH (source)-[r:TRANSFER_TO]->(target:Transaction)
                        WHERE target.dataset_id = $dataset_id
                          AND r.dataset_id = $dataset_id
                          AND target.time_step <= $cutoff
                        WITH gds.graph.project(
                            $graph_name,
                            source,
                            target,
                            {relationshipType: 'TRANSFER_TO'}
                        ) AS graph
                        RETURN graph.graphName AS graph_name
                        """,
                        graph_name=graph_name,
                        cutoff=int(cutoff),
                        dataset_id=self._dataset_id,
                    ).single(strict=True)
                    created = True
                    pagerank = _stream_algorithm(
                        session,
                        """
                        CALL gds.pageRank.stream(
                            $graph_name,
                            {maxIterations: 20, concurrency: 1}
                        )
                        YIELD nodeId, score
                        WITH gds.util.asNode(nodeId) AS n, score
                        WHERE n.time_step = $cutoff
                        RETURN n.tx_id AS tx_id, score AS pagerank
                        """,
                        graph_name,
                        int(cutoff),
                        "pagerank",
                    )
                    communities = _stream_algorithm(
                        session,
                        """
                        CALL gds.louvain.stream(
                            $graph_name,
                            {maxLevels: 10, concurrency: 1, randomSeed: 42}
                        )
                        YIELD nodeId, communityId
                        WITH gds.util.asNode(nodeId) AS n, communityId
                        RETURN n.tx_id AS tx_id, n.time_step AS time_step,
                               communityId AS community_id
                        """,
                        graph_name,
                        int(cutoff),
                        "community_id",
                    )
                    degrees = _stream_algorithm(
                        session,
                        """
                        CALL gds.degree.stream($graph_name, {orientation: 'UNDIRECTED'})
                        YIELD nodeId, score
                        WITH gds.util.asNode(nodeId) AS n, score
                        WHERE n.time_step = $cutoff
                        RETURN n.tx_id AS tx_id, score AS degree
                        """,
                        graph_name,
                        int(cutoff),
                        "degree",
                    )
                    community_sizes: dict[object, int] = {}
                    for row in communities:
                        community_id = row["community_id"]
                        community_sizes[community_id] = community_sizes.get(community_id, 0) + 1
                    communities_at_cutoff = [
                        row for row in communities if row["time_step"] == cutoff
                    ]
                    metrics = {
                        "pagerank": {row["tx_id"]: row["pagerank"] for row in pagerank},
                        "community_id": {
                            row["tx_id"]: row["community_id"] for row in communities_at_cutoff
                        },
                        "degree": {row["tx_id"]: row["degree"] for row in degrees},
                    }
                    expected_ids = set(metrics["pagerank"])
                    if any(set(metric) != expected_ids for metric in metrics.values()):
                        raise RuntimeError(
                            f"GDS algorithms returned inconsistent nodes at time step {cutoff}."
                        )
                    for tx_id in expected_ids:
                        community_id = metrics["community_id"][tx_id]
                        result_rows.append(
                            {
                                "tx_id": tx_id,
                                "pagerank": metrics["pagerank"][tx_id],
                                "community_id": community_id,
                                "community_size": community_sizes[community_id],
                                "degree": metrics["degree"][tx_id],
                            }
                        )
                finally:
                    if created:
                        session.run(
                            "CALL gds.graph.drop($graph_name, false) YIELD graphName "
                            "RETURN graphName",
                            graph_name=graph_name,
                        ).consume()

        graph_features = pd.DataFrame(result_rows)
        if graph_features.empty:
            raise RuntimeError("Neo4j GDS returned no graph features.")
        missing_columns = (set(GRAPH_FEATURE_COLUMNS) | {"community_id"}) - set(
            graph_features.columns
        )
        if missing_columns:
            raise RuntimeError(f"Graph feature extraction omitted: {sorted(missing_columns)}")
        if graph_features["tx_id"].duplicated().any():
            raise RuntimeError("Graph feature extraction returned duplicate transaction IDs.")
        return graph_features[
            ["tx_id", *GRAPH_FEATURE_COLUMNS, "community_id"]
        ]


def _batches(rows: list[dict[str, object]], batch_size: int) -> Iterator[list[dict[str, object]]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


def _stream_algorithm(
    session: object,
    query: str,
    graph_name: str,
    cutoff: int,
    metric: str,
) -> list[dict[str, object]]:
    result = session.run(query, graph_name=graph_name, cutoff=cutoff)
    return [
        {
            "tx_id": row["tx_id"],
            metric: row[metric],
            **({"time_step": row["time_step"]} if "time_step" in row.keys() else {}),
        }
        for row in result
    ]

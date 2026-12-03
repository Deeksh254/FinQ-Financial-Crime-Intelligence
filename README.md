# FinQ Financial Crime Intelligence

A reproducible temporal transaction-classification experiment using the Elliptic
Bitcoin transaction dataset, Neo4j Graph Data Science (GDS), scikit-learn, and
SHAP. The headline comparison uses the same classifiers with original tabular
features and with graph-derived features added.

## Pipeline

1. **Load and validate data:** read the three Elliptic CSV files and verify transaction IDs, labels, and edge endpoints.
2. **Temporal split:** assign complete, chronological time steps to 70% train, 15% validation, and 15% future test partitions. Unknown-label rows remain in the graph but are excluded from supervised fitting and metrics.
3. **Load Neo4j graph:** upsert transaction nodes and directed transfer relationships. Only known training labels are stored on nodes. Data is namespaced, so the pipeline does not clear unrelated Neo4j content.
4. **Compute graph signals:** for each time step, project only nodes and edges available up to that step; compute PageRank, Louvain community membership/size, and degree with GDS.
5. **Bridge to tabular features:** join graph measures to the original features. Undirected labelled-neighbour aggregates use only known training labels from strictly earlier time steps.
6. **Paired experiment:** train Logistic Regression and Random Forest on both feature sets. Use validation data to select each F1 threshold; do not tune on test labels.
7. **Evaluate and explain:** report illicit-class average precision (PR-AUC) and F1 on the future test set, and calculate SHAP importance for the graph-augmented Random Forest.
8. **Package evidence:** write a Markdown report, CSV tables, and a SHAP plot. Capture actual Neo4j Browser screenshots using the included queries.

The temporal graph snapshots also avoid using future edges when computing a
node's structural features. Louvain IDs are retained for inspection; community
size, not the arbitrary community ID, is used as a model feature.

## Data

Obtain the [Elliptic Data Set on Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
and put these files in `data/raw/`:

- `elliptic_txs_features.csv` — headerless transaction ID, time step, and numeric features.
- `elliptic_txs_edgelist.csv` — columns `txId1`, `txId2`.
- `elliptic_txs_classes.csv` — columns `txId`, `class` (`1`/`illicit`, `2`/`licit`, or `unknown`).

The dataset is not included in this repository. The loader fails explicitly if
files or expected columns are missing or inconsistent.

## Run locally (Windows PowerShell)

Python 3.10+ and Docker Compose are required. From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
$env:NEO4J_PASSWORD = "choose-a-local-password"
docker compose up -d
python -m finq.cli --data-dir data/raw --output-dir outputs
```

The Neo4j container installs the Graph Data Science plugin. Configure a remote
database with `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD` environment
variables. The default local connection is `bolt://localhost:7687` with user
`neo4j`; its initial password is the value of `NEO4J_PASSWORD`.

The temporal split is computed from all unique observed time steps rather than
hard-coded benchmark step numbers. Since Neo4j computes three algorithms for
each time-step snapshot, the full run can take several minutes and requires
enough memory for the largest historical graph.

## Outputs

The run creates (and `.gitignore` excludes) the following under `outputs/`:

- `temporal_assignments.csv` — transaction IDs, time steps, labels, and split.
- `graph_features.csv` — PageRank, community ID/size, and degree.
- `model_features.csv` — joined original and derived model inputs.
- `model_metrics.csv` — paired model results and validation-selected thresholds.
- `shap_importance.csv` and `shap_summary.png` — Random Forest explanations.
- `results.md` — temporal split summary, comparison table, and top SHAP features.

For Neo4j evidence, open Neo4j Browser at `http://localhost:7474`, run the first
query in [`cypher/inspect_graph.cypher`](./cypher/inspect_graph.cypher), then set
the returned namespace with `:param dataset_id => '...'`. Run the remaining
queries and save genuine screenshots in `screenshots/`. Include the screenshots alongside
`outputs/results.md` when sharing the experiment. No metrics or screenshots are
checked in because they must be generated from the actual dataset and database.

## Tests

```powershell
python -m pytest
```

The tests cover chronological split boundaries and prevent same-step or
non-training labels from entering the neighbour features.

// Find the dataset namespace loaded by the current pipeline run
MATCH (n:Transaction)
RETURN n.dataset_id AS dataset_id,
       count(n) AS transactions,
       count(DISTINCT n.time_step) AS time_steps
ORDER BY transactions DESC;

// Set the namespace chosen above in Neo4j Browser, for example:
// :param dataset_id => 'the_dataset_id'

// Inspect the time-step distribution stored in Neo4j
MATCH (n:Transaction)
WHERE n.dataset_id = $dataset_id
RETURN n.time_step AS time_step, count(*) AS transactions
ORDER BY time_step;

// Inspect a small part of the transfer graph in Neo4j Browser
MATCH path = (source:Transaction)-[:TRANSFER_TO]->(target:Transaction)
WHERE source.dataset_id = $dataset_id AND target.dataset_id = $dataset_id
RETURN path
LIMIT 50;

// Confirm labels are restricted to known training transactions
MATCH (n:Transaction)
WHERE n.dataset_id = $dataset_id
RETURN n.time_step AS time_step,
       count(n.training_label) AS training_labels,
       count(n) AS transactions
ORDER BY time_step;

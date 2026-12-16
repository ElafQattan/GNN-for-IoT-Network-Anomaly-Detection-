# Step 7 - Neo4j

One real test window (window 504: 278 devices, 297 links, 3 attackers) as a Neo4j graph.

| File | What it is |
|---|---|
| `export_to_neo4j.py` | Writes the two CSV files and `import.cypher` |
| `devices.csv`, `connections.csv` | The devices and their links |
| `import.cypher` | Copy the CSV files into the Neo4j `import` folder, then run this file |

Show every attacker and the devices it talked to:
```cypher
MATCH (a:Attacker)-[r:TALKS_TO]-(v:Device) RETURN a, r, v
```


## Methodology role

Neo4j is a supporting graph-inspection/integration component, rather than a separate model-evaluation result. Use it to inspect or present graph relationships as supported by the existing implementation. The core predictive evaluation remains documented in the synthetic, real-data, device-detection, connection-classification, and cross-dataset stages.

For the end-to-end reading order, start at the [repository overview](../README.md). Existing scripts and paths are unchanged.
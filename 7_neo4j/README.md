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

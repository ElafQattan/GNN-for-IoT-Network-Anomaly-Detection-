# 7. Neo4j

One real test window as a graph database, to look at what the GNN sees.

**Comes from:** [2. Real data](../02_real_data/): the device graphs.
**Leads to:** a visual check of the heterophily finding in [3c](../03_find_hacked_devices/#3c-why-the-graph-fails-on-zero-day): attackers sit among normal victims.

## The question

What does one window of real traffic look like as a graph, and where are the attackers in it?

## What we did and why

- **One zero-day test window** is exported: window 504, with 278 devices, 297 links and 3 attackers.
- **Why Neo4j:** it shows the graph interactively and can answer questions like "which devices did this attacker talk to?" with one query (Cypher).

```cypher
MATCH (a:Attacker)-[r:TALKS_TO]-(v:Device) RETURN a, r, v
```

## Conclusion

The 3 attackers (all backdoor) have 26 links, and 22 of them go to normal devices. One attacker alone talks to 20 normal devices. This is the picture the numbers give in 3c: an attacker's neighbours are mostly its normal victims.

## Files

| File | What it is |
|---|---|
| `export_to_neo4j.py` | Writes the two CSV files and `import.cypher` |
| `devices.csv`, `connections.csv` | The devices and their links |
| `import.cypher` | Copy the CSV files into the Neo4j `import` folder, then run this file |

## Run

```bash
python 07_neo4j/export_to_neo4j.py
```

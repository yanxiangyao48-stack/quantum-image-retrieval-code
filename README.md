# Quantum Image Retrieval: Conflict-Graph QUBO Solver

This repository provides the core model implementation used in our paper on image retrieval under a quantum-computing-inspired optimization framework.

## What is included

- `model.py`: Core `CIMSolver` class.
  - Conflict-graph construction from two input graphs.
  - QUBO/Ising model construction.
  - SA and TS solving interfaces (via Kaiwu SDK).
  - Graph similarity computation from selected node pairs.

## Academic code-release checklist (what reviewers usually expect)

When releasing code for a paper, reviewers and readers usually expect the following:

1. **Reproducibility**: clear environment and running instructions.
2. **No secrets**: no API keys, credentials, private URLs, or local absolute paths.
3. **Versioning**: a fixed commit/tag that corresponds to the submitted manuscript.
4. **Citation info**: a `CITATION.cff` or BibTeX entry.
5. **License clarity**: open-source license explicitly stated.
6. **Data statement**: where data comes from and how to prepare it.
7. **Scope statement**: what is implemented vs. what is omitted.

This repository is structured to satisfy these baseline requirements.

## Environment

- Python >= 3.9
- `numpy`
- `networkx`
- `kaiwu` (requires your own access and credentials)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Minimal usage pattern

```python
import networkx as nx
from model import CIMSolver

# Build/read two nx.Graph objects yourself
g1 = nx.Graph()
g2 = nx.Graph()

solver = CIMSolver(min_sim=0.75, distance_threshold=1.0, delta=0.5)
solver.prepare_model(g1, g2)

# Solve by SA
sol_dict, best, runtime = solver.sa_solve()
score = solver.compute_graph_similarity(g1, g2, sol_dict)
print(score, runtime)
```

## Notes for submission

- For double-blind review, do not include identifying metadata in the repository description.
- For camera-ready, create a tagged release and cite that exact version in the paper.

## Data and experiments

This repository contains the **core model code only**. Dataset preparation and full experiment scripts can be published in a separate `data/` or `experiments/` module if needed.

## Citation

Please use the metadata in `CITATION.cff`.

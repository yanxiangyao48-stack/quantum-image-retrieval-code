# Reproducibility Guide

## 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

Install and authenticate Kaiwu SDK according to your official channel.

## 2. Input format

`CIMSolver` expects two `networkx.Graph` objects as input.

## 3. Pipeline

1. Build two graphs `g1`, `g2`.
2. Call `prepare_model(g1, g2)`.
3. Call `sa_solve(...)` or `tabu_solve(...)`.
4. Call `compute_graph_similarity(g1, g2, sol_dict)`.

## 4. Determinism note

SA/TS are stochastic algorithms. For strict reproducibility, record:

- package versions,
- hardware and OS,
- random seed controls (if enabled in your solver backend),
- exact commit hash.

## 5. Security check before pushing

Run a quick grep to detect accidental secrets:

```bash
rg -n "sdk_code|user_id|token|password|apikey|secret" .
```

The result should contain no real credentials.

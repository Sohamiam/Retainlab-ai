# RetainLab AI

Churn prediction and retention experiment backend, built on the IBM Telco Customer
Churn dataset relabelled as SaaS accounts.

> **Portfolio project.** Billing, clickstream, support tickets, playbooks and
> experiment outcomes are synthetic. Nothing here shows real business impact.

## What it does

- Loads accounts and billing into PostgreSQL, and behaviour data into MongoDB
- Stores 75 retention playbooks with 384-dimension embeddings in pgvector
- Benchmarks Logistic Regression, Random Forest and a PyTorch fusion network
- Runs a simulated three-arm A/B test with proper statistical checks
- Serves health and experiment reports through FastAPI

```mermaid
flowchart LR
    D[Telco CSV] --> S[Seeding]
    S --> PG[(PostgreSQL + pgvector)]
    S --> M[(MongoDB)]
    D --> F[Feature pipeline]
    PG --> F
    M --> F
    F --> T[Model benchmark]
    T --> E[A/B experiment]
    E --> PG
    PG --> API[FastAPI]
```

## Tech stack

Python 3.11, FastAPI, SQLAlchemy, PostgreSQL 16, pgvector, MongoDB 7, pandas,
scikit-learn, PyTorch, SciPy, sentence-transformers, Docker Compose, pytest

## Quick start

You need Python 3.11, Docker with Compose, and `make`. On Windows, use WSL.
Run these from the project root:

```bash
make setup        # virtual environment, dependencies, dataset, embedding model
make up           # PostgreSQL and MongoDB
make test
make seed         # load data
make train        # benchmark the models
make experiment   # simulated A/B test
make run-api      # http://localhost:8000/docs
```

`make down` stops the databases. `make clean` also **deletes** the database volumes,
virtual environment, downloaded data and trained models.

| Endpoint | Returns |
|---|---|
| `GET /health` | Database status |
| `GET /experiments/{experiment_id}` | Experiment analysis, e.g. `retention-001` |

The database passwords in `.env.example` are for local development only.

## Model benchmark

Stratified 70/15/15 split, seed 42. Preprocessing is fitted on training data only.
The F1 threshold and early stopping use validation data. Scores below are from the
test set (1,057 accounts).

| Model | PR-AUC | ROC-AUC | F1 | Brier |
|---|---|---|---|---|
| Logistic Regression | 0.634 | 0.846 | 0.616 | 0.137 |
| Random Forest | 0.655 | 0.848 | 0.624 | 0.135 |
| PyTorch Fusion Net | 0.613 | 0.841 | 0.609 | 0.139 |
| Logistic Regression, no behaviour features | 0.647 | 0.850 | 0.626 | 0.136 |

Random guessing gives a PR-AUC of about 0.265. Lower Brier is better.

- The gaps are too small to name a clear winner from one split.
- The neural network did not beat the simpler models.
- Behaviour features showed no benefit. They are simulated without reading the churn
  label, which avoids leakage.
- The fusion network uses numeric inputs only, not ticket text.

## A/B experiment (simulated)

Active accounts with a Random Forest risk score of at least 0.30 are assigned by hash
to one of three arms. Retention lifts are **assumed** (discount +6 points, playbook
+8 points), as are offer costs (15% and 5% of monthly revenue).

| Arm | Accounts | Retained | Net MRR per account |
|---|---|---|---|
| Control | 391 | 55.8% | $42.48 |
| Flat discount | 341 | 59.8% | $38.80 |
| AI playbook (label only) | 357 | 66.1% | $46.53 |

Analysis covers sample ratio mismatch, two-proportion z-tests, 95% intervals, Holm
correction, Welch tests on net MRR and minimum detectable lift.

- Only the playbook retention lift is significant (adjusted p = 0.008).
- Neither net MRR difference is significant.
- The minimum detectable lift is about 11.7 points, so the test is underpowered for
  the assumed effects.
- Risk scores include accounts used to train the model.

## Project structure

```
backend/
  app/
    data/          dataset loading and playbook seeding
    db/            PostgreSQL schema and database clients
    ml/            features, fusion network, benchmark
    experiments/   assignment, simulation, statistics
    config.py
    main.py        FastAPI app
  tests/
  requirements.txt
docker-compose.yml
Makefile
.env.example
```

## Limitations and roadmap

- No retention agent, LLM integration or prompt evaluation yet
- No frontend yet
- No authentication; run it locally only
- Playbook outcome figures are invented and tagged `[SYNTHETIC EXAMPLE]`

## Data source

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d).
It is downloaded at setup. If the download fails, a generated substitute is used and
results will differ from those above.

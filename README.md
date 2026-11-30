# RetainLab AI (Phases 1 to 3)

A SaaS churn and retention project. **Phases 1 to 3 exist.** There is no agent, evaluation harness or frontend yet.

## Contents
- PostgreSQL 16 + pgvector: customers, billing, experiment assignments, playbooks
- MongoDB 7: clickstream events, support tickets, evaluation traces (indexes only)
- Seeding from the IBM Telco Customer Churn dataset (generated fallback if offline)
- 75 retention playbooks with 384-dimension embeddings
- FastAPI app with `/` and `/health`

## Quick start
Needs Python 3.11, Docker with Compose, and `make`.

```bash
make setup          # creates .env and venv, downloads data and embedding model
make up             # starts Postgres and MongoDB
make test
make seed
make train          # writes models and metrics to backend/artifacts
make experiment     # assigns at-risk accounts and prints the analysis
make run-api        # leave running
curl http://localhost:8000/health   # in a second terminal; expect "status":"ok"
```

If you ran an earlier version, run `docker compose down -v` first so the new
schema is applied (this deletes the database contents).

## About the data
- Telco is a consumer telecom dataset, relabelled here as SaaS accounts.
- Company names, billing, clickstream, tickets and playbooks are synthetic.
- Playbook outcome figures are invented and marked `[SYNTHETIC EXAMPLE]`.
- Behaviour data never reads the churn label. It follows a simulated risk flag
  based on contract, tenure and payment method, so it adds no real predictive
  signal beyond those attributes. Do not present model scores as real-world results.

## Expected counts after `make seed`
7,043 customers, 7,043 invoices, 75 playbooks, 11,315 tickets and about 596,000
clickstream events.

## Model benchmark (Phase 2)

Stratified 70/15/15 split, seed 42. Preprocessing is fitted on the training set, the
F1 threshold and early stopping use validation, and the table shows the test set.

| Model | PR-AUC | ROC-AUC | F1 | Brier | p95 ms |
|---|---|---|---|---|---|
| Logistic Regression | 0.634 | 0.846 | 0.616 | 0.137 | 0.06 |
| Random Forest | 0.655 | 0.848 | 0.624 | 0.135 | 4.82 |
| PyTorch Fusion Net | 0.613 | 0.841 | 0.609 | 0.139 | 0.16 |
| LogReg without behaviour features | 0.647 | 0.850 | 0.626 | 0.136 | - |

Test churn rate (PR-AUC of random guessing): 0.265. Selected on validation PR-AUC: Random Forest.

How to read it:
- The three models are close. On 1,057 test accounts, with one split, these gaps are
  too small to call a clear winner.
- The simulated behaviour features show no benefit, which is expected because they
  never see the churn label.
- Billing status and retry count are simulated too.
- p95 is model inference for one account on the build machine, without feature preparation.
- "Fusion" means three numeric branches (attributes, 90-day activity, behaviour totals).
  It does not use ticket text.

## Experiment engine (Phase 3)

**Outcomes are simulated. No offer was sent to anyone.**

- Eligible: accounts that have not churned and score 0.30 or higher with the Random Forest.
  The scores include accounts the model trained on.
- Arms: control, flat_discount, ai_playbook (a label only; no agent exists yet).
- Assignment is a hash of experiment and account ID. Re-running never reassigns anyone.
- Assumed retention lifts: discount +6 points, playbook +8 points. Assumed cost as a
  share of MRR: 15% and 5%.
- Analysis: sample ratio mismatch check, two-proportion z-test against control, 95%
  intervals, Holm correction, Welch test on net MRR, minimum detectable lift.
- API: `GET /experiments/retention-001`

Example run (1,089 accounts):

| Arm | Accounts | Retained | Net MRR per account |
|---|---|---|---|
| control | 391 | 55.8% | $42.48 |
| flat_discount | 341 | 59.8% | $38.80 |
| ai_playbook | 357 | 66.1% | $46.53 |

The playbook retention lift is 10.4 points (95% interval 3.4 to 17.3, adjusted p = 0.008).
The discount lift is not significant, and neither net MRR difference is. The minimum
detectable lift is about 11.7 points, so this sample is too small for effects of the
assumed size. A significant result can easily overstate the true effect.

`make seed` clears assignments. To compare a different setup, use a new ID:
`backend/venv/bin/python -m backend.app.experiments.run --id retention-002`

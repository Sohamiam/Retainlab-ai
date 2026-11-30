"""Score active accounts with the Phase 2 Random Forest, enrol the at-risk ones, report."""
from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd
from sqlalchemy import text

from backend.app.data.ingest import _customer_id
from backend.app.db.postgres import get_sync_engine
from backend.app.experiments.engine import experiment_report, run_experiment
from backend.app.ml.features import load_dataset
from backend.app.ml.train_benchmark import ARTIFACTS


def eligible_accounts(min_risk: float) -> list[tuple[str, float, float]]:
    path = ARTIFACTS / "random_forest.joblib"
    if not path.exists():
        raise SystemExit("No trained model. Run `make train` first.")
    bundle = joblib.load(path)  # only load model files you created yourself
    data = load_dataset()
    frame = pd.concat([data.static, data.behaviour], axis=1)
    risk = bundle["model"].predict_proba(bundle["encoder"].transform(frame).astype("float32"))[:, 1]
    with get_sync_engine().connect() as conn:
        mrr = dict(conn.execute(text("SELECT customer_id, mrr_usd FROM subscriptions_billing")).all())
    # load_dataset() returns rows ordered by customer_id, one per account.
    ids = [_customer_id(i) for i in range(len(data.y))]
    return [(c, float(r), float(mrr[c]))
            for c, r, churned in zip(ids, risk, data.y) if not churned and r >= min_risk]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", default="retention-001")
    parser.add_argument("--min-risk", type=float, default=0.30)
    args = parser.parse_args()
    added = run_experiment(args.id, eligible_accounts(args.min_risk))
    report = experiment_report(args.id)
    if report is None:
        raise SystemExit("No eligible accounts.")
    (ARTIFACTS / f"experiment_{args.id}.json").write_text(json.dumps(report, indent=2))
    print(f"[experiment] {added} new assignments. OUTCOMES ARE SIMULATED.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

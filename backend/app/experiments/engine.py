"""Deterministic assignment, SIMULATED outcomes and analysis from Postgres.

No campaign is actually run. Outcomes are drawn from the assumptions in
SIMULATED_LIFT, so results show that the pipeline works, not that any offer does.
"""
from __future__ import annotations

import hashlib

import numpy as np
from sqlalchemy import text

from backend.app.db.postgres import get_sync_session
from backend.app.experiments.stats import analyse

VARIANTS = ("control", "flat_discount", "ai_playbook")
SIMULATED_LIFT = {"control": 0.0, "flat_discount": 0.06, "ai_playbook": 0.08}  # assumptions
OFFER_COST = {"control": 0.0, "flat_discount": 0.15, "ai_playbook": 0.05}  # share of MRR


def _uniform(*parts: str) -> float:
    digest = hashlib.sha256(":".join(parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_variant(experiment_id: str, customer_id: str) -> str:
    return VARIANTS[int(_uniform("assign", experiment_id, customer_id) * len(VARIANTS))]


def simulate_outcome(experiment_id: str, customer_id: str, variant: str,
                     risk: float, mrr: float) -> tuple[bool, float]:
    probability = float(np.clip(1 - risk + SIMULATED_LIFT[variant], 0, 1))
    retained = _uniform("outcome", experiment_id, customer_id) < probability
    net_mrr = round(mrr * (1 - OFFER_COST[variant]), 2) if retained else 0.0
    return retained, net_mrr


def run_experiment(experiment_id: str, eligible: list[tuple[str, float, float]]) -> int:
    """`eligible` holds (customer_id, churn_risk, mrr). Safe to re-run: existing
    rows are never reassigned or overwritten. Returns the number of new rows."""
    rows = []
    for customer_id, risk, mrr in eligible:
        variant = assign_variant(experiment_id, customer_id)
        retained, net_mrr = simulate_outcome(experiment_id, customer_id, variant, risk, mrr)
        rows.append({"e": experiment_id, "c": customer_id, "v": variant, "r": retained, "m": net_mrr})
    if not rows:
        return 0
    count = text("SELECT count(*) FROM experiment_assignments WHERE experiment_id = :e")
    with get_sync_session() as session:  # one transaction
        before = session.execute(count, {"e": experiment_id}).scalar_one()
        session.execute(text(
            "INSERT INTO experiment_assignments "
            "(experiment_id, customer_id, variant, retained_30d, net_mrr_30d) "
            "VALUES (:e, :c, :v, :r, :m) ON CONFLICT (experiment_id, customer_id) DO NOTHING"), rows)
        return session.execute(count, {"e": experiment_id}).scalar_one() - before


def experiment_report(experiment_id: str) -> dict | None:
    with get_sync_session() as session:
        rows = session.execute(text(
            "SELECT variant, retained_30d, net_mrr_30d FROM experiment_assignments "
            "WHERE experiment_id = :e AND retained_30d IS NOT NULL"), {"e": experiment_id}).all()
    if not rows:
        return None
    arms: dict[str, dict] = {}
    for variant, retained, net_mrr in rows:
        arm = arms.setdefault(variant, {"retained": [], "net_mrr": []})
        arm["retained"].append(bool(retained))
        arm["net_mrr"].append(float(net_mrr))
    return {"experiment_id": experiment_id, "simulated_outcomes": True, **analyse(arms)}

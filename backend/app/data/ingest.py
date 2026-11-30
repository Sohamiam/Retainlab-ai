"""
Deterministic ETL: Telco Customer Churn -> B2B SaaS customers + billing + clickstream + tickets.
SEED=42 enforced. Falls back to a distribution-matched generator if the dataset is unreachable.
"""
from __future__ import annotations

import hashlib
import asyncio
import io
import os
import random
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from pymongo import MongoClient
from sqlalchemy import text
from tqdm import tqdm

from backend.app.config import get_settings
from backend.app.db.postgres import get_sync_session
from backend.app.db.mongo import close_mongo, ensure_mongo_indexes

ROOT = Path(__file__).resolve().parents[3]  # retainlab-ai/
RAW_DIR = ROOT / "data" / "raw"
TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

SEED = 42
rng = np.random.default_rng(SEED)
py_rng = random.Random(SEED)


# ---------------------------------------------------------------------------
# Fetch / fallback
# ---------------------------------------------------------------------------
def fetch_telco_dataset() -> pd.DataFrame:
    """Return the canonical Telco CSV as a DataFrame, generating a synthetic
    distribution-matched fallback if the network fetch fails."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    local = RAW_DIR / "Telco-Customer-Churn.csv"

    if local.exists():
        return pd.read_csv(local)

    try:
        import requests  # local import so offline fallback still works
        r = requests.get(TELCO_URL, timeout=15)
        r.raise_for_status()
        local.write_bytes(r.content)
        return pd.read_csv(io.StringIO(r.content.decode("utf-8")))
    except Exception:
        print("[ingest] Network fetch failed — generating distribution-matched fallback.")
        df = _generate_telco_fallback(n=7043)
        df.to_csv(local, index=False)
        return df


def _generate_telco_fallback(n: int) -> pd.DataFrame:
    """Reproduce Telco marginal distributions: ~26.5% churn, tenure right-skewed,
    MonthlyCharges log-normal, payment-method skew toward electronic check."""
    df = pd.DataFrame()
    df["customerID"] = [f"CUST-{i:05d}" for i in range(n)]
    df["gender"] = rng.choice(["Female", "Male"], size=n)
    df["SeniorCitizen"] = rng.choice([0, 1], size=n, p=[0.84, 0.16])
    df["Partner"] = rng.choice(["Yes", "No"], size=n, p=[0.48, 0.52])
    df["Dependents"] = rng.choice(["Yes", "No"], size=n, p=[0.30, 0.70])
    df["tenure"] = np.clip(
        rng.integers(0, 73, size=n) + rng.exponential(6, size=n).astype(int), 0, 72
    )
    df["PhoneService"] = rng.choice(["Yes", "No"], size=n, p=[0.90, 0.10])
    df["InternetService"] = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n, p=[0.34, 0.44, 0.22]
    )
    df["Contract"] = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.21, 0.24]
    )
    df["PaperlessBilling"] = rng.choice(["Yes", "No"], size=n, p=[0.60, 0.40])
    df["PaymentMethod"] = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n,
        p=[0.34, 0.23, 0.22, 0.21],
    )
    df["MonthlyCharges"] = np.round(
        np.clip(rng.lognormal(mean=3.9, sigma=0.5, size=n), 18.0, 118.0), 2
    )
    df["TotalCharges"] = np.round(df["tenure"] * df["MonthlyCharges"] * rng.uniform(0.95, 1.05, n), 2)

    # Churn probability conditioned on contract + tenure + monthly charges (mimics Telco).
    p = np.full(n, 0.265)
    p[df["Contract"].values == "Month-to-month"] += 0.18
    p[df["Contract"].values == "Two year"] -= 0.15
    p[df["tenure"].values < 12] += 0.10
    p[df["tenure"].values > 48] -= 0.10
    p[df["PaymentMethod"].values == "Electronic check"] += 0.08
    p[df["InternetService"].values == "Fiber optic"] += 0.05
    # Shift all probabilities so the mean matches the real Telco churn rate.
    lo, hi = -0.5, 0.5
    for _ in range(40):
        mid = (lo + hi) / 2
        if np.clip(p + mid, 0.02, 0.95).mean() > 0.265:
            hi = mid
        else:
            lo = mid
    p = np.clip(p + lo, 0.02, 0.95)
    df["Churn"] = np.where(rng.random(n) < p, "Yes", "No")
    return df


# ---------------------------------------------------------------------------
# Mapping: Telco -> B2B SaaS
# ---------------------------------------------------------------------------
_COMPANY_PREFIXES = [
    "Northwind", "Acme", "Helios", "Quanta", "Lumen", "Vertex", "Orion",
    "Nimbus", "Cobalt", "Apex", "Meridian", "Stratos", "Pulsar", "Zenith",
    "Axiom", "Cipher", "Forge", "Helix", "Ion", "Kestrel", "Lattice",
]
_COMPANY_SUFFIXES = [
    "Labs", "Systems", "Industries", "Group", "Partners", "Technologies",
    "Solutions", "Ventures", "Capital", "Analytics", "Dynamics", "Networks",
]


def _company_name(cid: str) -> str:
    h = int(hashlib.sha256(cid.encode()).hexdigest()[:8], 16)
    pre = _COMPANY_PREFIXES[h % len(_COMPANY_PREFIXES)]
    suf = _COMPANY_SUFFIXES[(h >> 8) % len(_COMPANY_SUFFIXES)]
    tag = (h >> 16) % 999
    return f"{pre} {suf} #{tag:03d}"


def _tier_from_charges(monthly: float) -> str:
    if monthly < 45:
        return "Starter"
    if monthly < 85:
        return "Growth"
    return "Enterprise"


def _contract_type(contract: str) -> str:
    return {"Month-to-month": "monthly", "One year": "annual", "Two year": "multi-year"}[contract]


def _signup_date(ref: date, tenure_months: int) -> date:
    return ref - timedelta(days=tenure_months * 30 + py_rng.randint(0, 14))


def _customer_id(position: int) -> str:
    """Telco IDs look like '7590-VHVEG', so number customers by row position."""
    return f"C{position + 1:06d}"


def _latent_risk(df: pd.DataFrame) -> np.ndarray:
    """Simulated 'disengaged' flag that drives behaviour, tickets and payment
    failures. It uses account attributes plus random noise and never reads the
    Churn column, so the generated data cannot leak the label."""
    p = np.full(len(df), 0.22)
    p[df["Contract"].values == "Month-to-month"] += 0.12
    p[df["Contract"].values == "Two year"] -= 0.12
    p[df["tenure"].values < 12] += 0.10
    p[df["PaymentMethod"].values == "Electronic check"] += 0.08
    return np.random.default_rng(SEED + 1).random(len(df)) < np.clip(p, 0.02, 0.95)


# ---------------------------------------------------------------------------
# Postgres load
# ---------------------------------------------------------------------------
def _load_postgres(df: pd.DataFrame) -> None:
    ref = date(2026, 11, 29)  # current date anchor
    customers, billing = [], []

    at_risk_flags = _latent_risk(df)
    for position, (_, row) in enumerate(df.iterrows()):
        cid = _customer_id(position)
        at_risk = bool(at_risk_flags[position])
        tenure = int(row["tenure"])
        mrr = float(row["MonthlyCharges"])
        tier = _tier_from_charges(mrr)
        contract = _contract_type(row["Contract"])
        signup = _signup_date(ref, tenure)
        churned = row["Churn"] == "Yes"

        customers.append(
            (cid, _company_name(cid), tier, signup, tenure, contract, churned)
        )

        # 1 invoice per customer (simplified but realistic for seed)
        inv_id = f"INV-{cid[1:]}"
        status = "failed" if py_rng.random() < (0.35 if at_risk else 0.03) else "paid"
        retry = py_rng.randint(1, 4) if status == "failed" else 0
        billing.append(
            (inv_id, cid, round(mrr, 2), "monthly" if contract == "monthly" else "annual", status, retry, ref - timedelta(days=py_rng.randint(0, 25)))
        )

    with get_sync_session() as sess:
        sess.execute(text("TRUNCATE experiment_assignments, subscriptions_billing, customers RESTART IDENTITY"))
        sess.execute(
            text(
                "INSERT INTO customers "
                "(customer_id, company_name, tier, signup_date, tenure_months, contract_type, is_churned) "
                "VALUES (:customer_id, :company_name, :tier, :signup_date, :tenure_months, :contract_type, :is_churned)"
            ),
            [dict(zip(('customer_id', 'company_name', 'tier', 'signup_date', 'tenure_months', 'contract_type', 'is_churned'), r)) for r in customers],
        )
        sess.execute(
            text(
                "INSERT INTO subscriptions_billing "
                "(invoice_id, customer_id, mrr_usd, billing_cycle, payment_status, retry_count, invoice_date) "
                "VALUES (:invoice_id, :customer_id, :mrr_usd, :billing_cycle, :payment_status, :retry_count, :invoice_date)"
            ),
            [dict(zip(('invoice_id', 'customer_id', 'mrr_usd', 'billing_cycle', 'payment_status', 'retry_count', 'invoice_date'), r)) for r in billing],
        )

    print(f"[ingest] Postgres: {len(customers)} customers, {len(billing)} invoices.")


# ---------------------------------------------------------------------------
# Mongo load: clickstream + support tickets
# ---------------------------------------------------------------------------
_EVENT_TYPES = [
    "session_start", "dashboard_view", "api_call", "export_data",
    "seat_added", "seat_removed", "api_key_rotated", "api_key_revoked",
    "integration_connected", "integration_disconnected", "admin_login",
    "report_downloaded", "invite_sent",
]

_TICKET_SUBJECTS = [
    ("billing", "Invoice discrepancy on last cycle"),
    ("billing", "Unexpected charge after downgrade"),
    ("billing", "Refund request — duplicate payment"),
    ("latency", "Dashboard loading >8s in EU region"),
    ("latency", "API p99 spiked to 2.1s yesterday"),
    ("latency", "Webhooks timing out intermittently"),
    ("onboarding", "SSO SAML setup failing"),
    ("onboarding", "Need help migrating from competitor"),
    ("onboarding", "Custom role permissions unclear"),
    ("feature", "How do I enable audit logs?"),
    ("feature", "Bulk import CSV format documentation"),
    ("feature", "Request: Slack integration for alerts"),
    ("competitive", "Evaluating CompetitorX — pricing concerns"),
    ("competitive", "CompetitorY offered us 30% off to switch"),
    ("competitive", "Missing feature vs CompetitorZ"),
    ("bug", "Exported CSV has corrupted UTF-8"),
    ("bug", "Dashboard chart shows NaN for last 7 days"),
    ("bug", "Login loop after password reset"),
]


def _decay_factor(at_risk: bool, days_ago: int) -> float:
    """At-risk accounts show behavioral decay in the most recent 30 days."""
    if not at_risk:
        return 1.0
    if days_ago < 7:
        return 0.15
    if days_ago < 14:
        return 0.35
    if days_ago < 30:
        return 0.65
    return 1.0


def _generate_clickstream(cid: str, at_risk: bool, ref: datetime) -> list[dict]:
    n_events = py_rng.randint(40, 140)
    events = []
    for _ in range(n_events):
        day_offset = py_rng.randint(0, 89)
        decay = _decay_factor(at_risk, day_offset)
        if py_rng.random() > decay:
            continue
        ts = ref - timedelta(days=day_offset, hours=py_rng.randint(0, 23), minutes=py_rng.randint(0, 59))
        etype = py_rng.choice(_EVENT_TYPES)
        if at_risk and day_offset <= 30 and py_rng.random() < 0.25:
            etype = py_rng.choice(["export_data", "seat_removed", "api_key_revoked"])
        events.append(
            {
                "customer_id": cid,
                "event_type": etype,
                "timestamp": ts,
                "session_id": uuid.uuid5(uuid.NAMESPACE_DNS, f"{cid}-{ts.isoformat()}").hex[:12],
                "metadata": {"ua": "retainlab-seed/1.0"},
            }
        )
    return events


def _generate_tickets(cid: str, at_risk: bool, ref: datetime) -> list[dict]:
    n_tickets = py_rng.randint(0, 2) if not at_risk else py_rng.randint(1, 5)
    tickets = []
    for i in range(n_tickets):
        cat, subj = py_rng.choice(_TICKET_SUBJECTS)
        created = ref - timedelta(days=py_rng.randint(0, 60), hours=py_rng.randint(0, 23))
        priority = py_rng.choices(["low", "medium", "high", "sev1"], weights=[0.4, 0.35, 0.2, 0.05])[0]
        escalated = priority in ("high", "sev1") and py_rng.random() < 0.6
        status = "resolved" if (not at_risk or py_rng.random() < 0.4) else "open"
        messages = [
            {"sender": "customer", "text": f"Hi, {subj.lower()}. Please advise.", "ts": created},
            {"sender": "agent", "text": "Thanks for reaching out. Looking into this now.", "ts": created + timedelta(minutes=12)},
        ]
        if py_rng.random() < 0.5:
            messages.append(
                {"sender": "customer", "text": "Any update? This is blocking our team.", "ts": created + timedelta(hours=6)}
            )
        tickets.append(
            {
                "ticket_id": f"TKT-{cid[1:]}-{i:03d}",
                "customer_id": cid,
                "category": cat,
                "subject": subj,
                "priority": priority,
                "status": status,
                "escalated": escalated,
                "created_at": created,
                "messages": messages,
            }
        )
    return tickets


def _load_mongo(df: pd.DataFrame) -> None:
    settings = get_settings()
    ref = datetime(2026, 11, 29, 12, 0, 0)
    at_risk_flags = _latent_risk(df)

    events_buf, tickets_buf = [], []
    for position in tqdm(range(len(df)), desc="[ingest] Mongo events+tickets"):
        cid = _customer_id(position)
        at_risk = bool(at_risk_flags[position])
        events_buf.extend(_generate_clickstream(cid, at_risk, ref))
        tickets_buf.extend(_generate_tickets(cid, at_risk, ref))

    # Seeding is a batch job, so use the synchronous driver.
    client = MongoClient(settings.mongo_url, serverSelectionTimeoutMS=5000)
    db = client[settings.mongo_db]

    # Bulk write in chunks
    cs = db["clickstream_events"]
    tk = db["support_tickets"]
    cs.delete_many({})
    tk.delete_many({})

    chunk = 2000
    for i in range(0, len(events_buf), chunk):
        cs.insert_many(events_buf[i : i + chunk], ordered=False)
    for i in range(0, len(tickets_buf), chunk):
        tk.insert_many(tickets_buf[i : i + chunk], ordered=False)

    client.close()
    print(f"[ingest] Mongo: {len(events_buf)} clickstream events, {len(tickets_buf)} tickets.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_full_ingest() -> None:
    os.environ.setdefault("SEED", str(SEED))
    print(f"[ingest] SEED={SEED}")
    df = fetch_telco_dataset()
    print(f"[ingest] Loaded {len(df)} rows from Telco dataset.")
    _load_postgres(df)
    _load_mongo(df)


async def _create_indexes() -> None:
    await ensure_mongo_indexes()
    await close_mongo()


if __name__ == "__main__":
    asyncio.run(_create_indexes())
    run_full_ingest()

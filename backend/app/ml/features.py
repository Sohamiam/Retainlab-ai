"""Feature pipeline: Telco attributes + Postgres billing + Mongo behaviour."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from pymongo import MongoClient
from sqlalchemy import text

from backend.app.config import get_settings
from backend.app.data.ingest import _customer_id, fetch_telco_dataset
from backend.app.db.postgres import get_sync_engine

REF = datetime(2026, 11, 29, 12, 0, 0)  # same anchor as the seeder
DAYS = 90
CHANNELS = ("all", "export_data", "seat_removed", "api_key_revoked")


@dataclass
class Dataset:
    static: pd.DataFrame   # account and billing attributes
    behaviour: pd.DataFrame  # aggregated clickstream and ticket features
    sequence: np.ndarray   # (accounts, channels, days), oldest day first
    y: np.ndarray


def build_features(accounts: pd.DataFrame, events: pd.DataFrame, tickets: pd.DataFrame) -> Dataset:
    """Pure function. `accounts` needs customer_id, Churn, billing and Telco columns."""
    accounts = accounts.reset_index(drop=True)
    row_of = pd.Series(accounts.index, index=accounts["customer_id"])

    static = accounts.drop(columns=["customer_id", "customerID", "Churn"], errors="ignore").copy()
    if "TotalCharges" in static:  # blank for brand-new accounts in the real file
        static["TotalCharges"] = pd.to_numeric(static["TotalCharges"], errors="coerce").fillna(0.0)

    sequence = np.zeros((len(accounts), len(CHANNELS), DAYS), dtype=np.float32)
    days_ago = (pd.Timestamp(REF) - events["timestamp"]).dt.days
    keep = days_ago.between(0, DAYS - 1) & events["customer_id"].isin(row_of.index)
    ev = events[keep]
    rows = row_of.loc[ev["customer_id"]].to_numpy()
    cols = DAYS - 1 - days_ago[keep].to_numpy()
    np.add.at(sequence, (rows, 0, cols), 1.0)
    for channel, name in enumerate(CHANNELS[1:], start=1):
        mask = (ev["event_type"] == name).to_numpy()
        np.add.at(sequence, (rows[mask], channel, cols[mask]), 1.0)

    total = sequence[:, 0]
    behaviour = pd.DataFrame(index=accounts.index)
    behaviour["events_7d"] = total[:, -7:].sum(1)
    behaviour["events_30d"] = total[:, -30:].sum(1)
    behaviour["events_prior_60d"] = total[:, :-30].sum(1)
    behaviour["recent_ratio"] = behaviour["events_30d"] / (behaviour["events_prior_60d"] / 2 + 1)
    for channel, name in enumerate(CHANNELS[1:], start=1):
        behaviour[f"{name}_30d"] = sequence[:, channel, -30:].sum(1)

    t = tickets.assign(
        ticket=1,
        open=tickets["status"].eq("open"),
        escalated=tickets["escalated"].astype(bool),
        sev1=tickets["priority"].eq("sev1"),
        competitive=tickets["category"].eq("competitive"),
    )
    names = ["ticket", "open", "escalated", "sev1", "competitive"]
    counts = t.groupby("customer_id")[names].sum().reindex(accounts["customer_id"], fill_value=0)
    for name in names:
        behaviour[f"tickets_{name}"] = counts[name].to_numpy(dtype=float)

    y = accounts["Churn"].eq("Yes").to_numpy(dtype=np.int64)
    return Dataset(static, behaviour, sequence, y)


def load_dataset() -> Dataset:
    settings = get_settings()
    raw = fetch_telco_dataset()
    raw["customer_id"] = [_customer_id(i) for i in range(len(raw))]

    with get_sync_engine().connect() as conn:
        db = pd.read_sql(text(
            "SELECT c.customer_id, c.is_churned, b.payment_status, b.retry_count "
            "FROM customers c JOIN subscriptions_billing b USING (customer_id)"), conn)
    accounts = raw.merge(db, on="customer_id", how="inner", validate="one_to_one")
    if len(accounts) != len(raw) or not (accounts["is_churned"] == accounts["Churn"].eq("Yes")).all():
        raise RuntimeError("Database does not match the dataset. Run `make seed` again.")
    accounts = accounts.drop(columns="is_churned").sort_values("customer_id")

    client = MongoClient(settings.mongo_url, serverSelectionTimeoutMS=5000)
    mongo = client[settings.mongo_db]
    events = pd.DataFrame(mongo["clickstream_events"].find(
        {}, {"_id": 0, "customer_id": 1, "event_type": 1, "timestamp": 1}, batch_size=10000))
    tickets = pd.DataFrame(mongo["support_tickets"].find(
        {}, {"_id": 0, "customer_id": 1, "status": 1, "escalated": 1, "priority": 1, "category": 1}))
    client.close()
    if events.empty or tickets.empty:
        raise RuntimeError("MongoDB is empty. Run `make seed` first.")
    return build_features(accounts, events, tickets)

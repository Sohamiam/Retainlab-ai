import numpy as np
import pandas as pd

from backend.app.ml.features import REF, build_features
from backend.app.ml.train_benchmark import run_benchmark, split_indices


def tiny(n=200):
    ids = [f"C{i:06d}" for i in range(1, n + 1)]
    accounts = pd.DataFrame({
        "customer_id": ids,
        "Churn": ["Yes" if i % 4 == 0 else "No" for i in range(n)],
        "tenure": np.arange(n) % 72,
        "Contract": ["Month-to-month", "One year"] * (n // 2),
        "TotalCharges": [" "] + ["10.5"] * (n - 1),
    })
    events = pd.DataFrame({
        "customer_id": ids + [ids[0]],
        "event_type": ["export_data"] * (n + 1),
        "timestamp": [REF - pd.Timedelta(days=1)] * n + [REF - pd.Timedelta(days=80)],
    })
    tickets = pd.DataFrame({"customer_id": [ids[0]], "status": ["open"], "escalated": [True],
                            "priority": ["sev1"], "category": ["billing"]})
    return accounts, events, tickets


def test_features_and_label_excluded():
    data = build_features(*tiny())
    assert not {"Churn", "customer_id"} & set(data.static.columns)
    assert data.static["TotalCharges"].iloc[0] == 0
    assert data.behaviour["events_7d"].iloc[0] == 1
    assert data.behaviour["events_prior_60d"].iloc[0] == 1
    assert data.behaviour["tickets_open"].tolist()[:2] == [1.0, 0.0]


def test_splits_do_not_overlap():
    y = build_features(*tiny()).y
    train, val, test = split_indices(y, 0.15, 0.15, 42)
    assert len(set(train) | set(val) | set(test)) == len(y) == len(train) + len(val) + len(test)


def test_benchmark_runs(tmp_path):
    report = run_benchmark(build_features(*tiny()), tmp_path, 42, 0.15, 0.15)
    assert len(report["models"]) == 3
    assert (tmp_path / "metrics.json").exists()

from datetime import datetime

from backend.app.config import Settings
from backend.app.data import ingest
from backend.app.data.playbooks_seed import PLAYBOOKS


def test_cors_origins_from_env(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "http://a.test, http://b.test")
    assert Settings().cors_origins == ["http://a.test", "http://b.test"]


def test_fallback_churn_rate():
    df = ingest._generate_telco_fallback(7043)
    assert 0.25 < (df["Churn"] == "Yes").mean() < 0.28


def test_behaviour_does_not_depend_on_label():
    df = ingest._generate_telco_fallback(500)
    flipped = df.assign(Churn=df["Churn"].map({"Yes": "No", "No": "Yes"}))
    assert (ingest._latent_risk(df) == ingest._latent_risk(flipped)).all()


def test_at_risk_activity_drops_recently():
    ref = datetime(2026, 11, 29, 12)
    ages = [
        (ref - e["timestamp"]).days
        for i in range(300)
        for e in ingest._generate_clickstream(str(i), True, ref)
    ]
    assert sum(a < 7 for a in ages) < sum(a >= 83 for a in ages) / 2


def test_playbooks_count():
    assert len(PLAYBOOKS) == 75

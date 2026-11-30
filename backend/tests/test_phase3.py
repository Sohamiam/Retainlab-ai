import numpy as np
import pytest

from backend.app.experiments.engine import VARIANTS, assign_variant, simulate_outcome
from backend.app.experiments.stats import analyse, holm, srm_p_value, two_proportions


def test_assignment_is_stable_and_balanced():
    ids = [f"C{i:06d}" for i in range(30000)]
    first = [assign_variant("x", i) for i in ids]
    assert first == [assign_variant("x", i) for i in ids]
    assert srm_p_value([first.count(v) for v in VARIANTS]) > 0.001


def test_two_proportions_known_value():
    result = two_proportions(100, 200, 120, 200)
    assert result["p_value"] == pytest.approx(0.0442, abs=0.0005)
    assert result["lift"] == pytest.approx(0.10)


def test_holm():
    assert holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])


def test_false_positive_rate_without_any_effect():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(1000):
        arms = {v: {"retained": list(rng.random(300) < 0.6), "net_mrr": list(rng.random(300))}
                for v in VARIANTS}
        hits += any(c["significant"] for c in analyse(arms)["vs_control"].values())
    assert 0.02 < hits / 1000 < 0.08


def test_lost_account_earns_nothing():
    assert simulate_outcome("x", "C1", "control", risk=1.0, mrr=100.0) == (False, 0.0)


def test_missing_control_is_rejected():
    with pytest.raises(ValueError):
        analyse({"ai_playbook": {"retained": [True, False], "net_mrr": [1.0, 0.0]}})

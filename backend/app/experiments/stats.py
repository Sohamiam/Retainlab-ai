"""Statistics for a three-arm retention experiment. Pure functions, no database."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

ALPHA = 0.05


def srm_p_value(counts: list[int]) -> float:
    """Sample ratio mismatch: are the arms the expected equal sizes?"""
    return float(stats.chisquare(counts).pvalue)


def two_proportions(x_control: int, n_control: int, x_treat: int, n_treat: int) -> dict:
    """Pooled z-test for the difference, with an unpooled 95% interval."""
    p_c, p_t = x_control / n_control, x_treat / n_treat
    pooled = (x_control + x_treat) / (n_control + n_treat)
    se_null = math.sqrt(pooled * (1 - pooled) * (1 / n_control + 1 / n_treat))
    p_value = 2 * stats.norm.sf(abs(p_t - p_c) / se_null) if se_null > 0 else 1.0
    se = math.sqrt(p_c * (1 - p_c) / n_control + p_t * (1 - p_t) / n_treat)
    half = stats.norm.ppf(1 - ALPHA / 2) * se
    return {"lift": p_t - p_c, "ci_low": p_t - p_c - half, "ci_high": p_t - p_c + half,
            "p_value": float(p_value)}


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment for testing several arms against one control."""
    order = np.argsort(p_values)
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def minimum_detectable_effect(baseline: float, n_per_arm: int, power: float = 0.8,
                              comparisons: int = 2) -> float:
    """Approximate smallest absolute retention lift this sample can detect."""
    z = stats.norm.ppf(1 - ALPHA / (2 * comparisons)) + stats.norm.ppf(power)
    return float(z * math.sqrt(2 * baseline * (1 - baseline) / n_per_arm))


def analyse(arms: dict[str, dict]) -> dict:
    """`arms` maps variant -> {"retained": [bool], "net_mrr": [float]}."""
    names = ["control"] + sorted(n for n in arms if n != "control")
    if "control" not in arms or len(names) < 2 or any(len(arms[n]["retained"]) < 2 for n in names):
        raise ValueError("need a control arm and at least one treatment, each with 2+ results")

    summary = {
        n: {"n": len(arms[n]["retained"]),
            "retention": float(np.mean(arms[n]["retained"])),
            "net_mrr_per_account": float(np.mean(arms[n]["net_mrr"]))}
        for n in names
    }
    control = arms["control"]
    comparisons = {}
    for n in names[1:]:
        result = two_proportions(sum(control["retained"]), len(control["retained"]),
                                 sum(arms[n]["retained"]), len(arms[n]["retained"]))
        welch = stats.ttest_ind(arms[n]["net_mrr"], control["net_mrr"], equal_var=False)
        interval = welch.confidence_interval(1 - ALPHA)
        result["net_mrr_lift"] = float(np.mean(arms[n]["net_mrr"]) - np.mean(control["net_mrr"]))
        result["net_mrr_ci_low"] = float(interval.low)
        result["net_mrr_ci_high"] = float(interval.high)
        result["net_mrr_p_value"] = float(welch.pvalue)
        comparisons[n] = result

    # Retention is the primary metric. Net MRR is secondary and also Holm-adjusted.
    for key, adjusted_key in (("p_value", "p_value_holm"), ("net_mrr_p_value", "net_mrr_p_value_holm")):
        for n, value in zip(comparisons, holm([c[key] for c in comparisons.values()])):
            comparisons[n][adjusted_key] = value
    for c in comparisons.values():
        c["significant"] = c["p_value_holm"] < ALPHA

    srm = srm_p_value([summary[n]["n"] for n in names])
    return {
        "arms": summary,
        "vs_control": comparisons,
        "srm_p_value": srm,
        "srm_ok": srm >= 0.001,
        "minimum_detectable_lift": minimum_detectable_effect(
            summary["control"]["retention"], min(s["n"] for s in summary.values()),
            comparisons=len(comparisons)),
    }

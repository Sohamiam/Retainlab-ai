"""Benchmark Logistic Regression, Random Forest and a PyTorch fusion net."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.app.config import get_settings
from backend.app.ml.features import Dataset, load_dataset
from backend.app.ml.fusion import predict, train_fusion

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


def split_indices(y: np.ndarray, val_frac: float, test_frac: float, seed: int):
    everything = np.arange(len(y))
    rest, test = train_test_split(everything, test_size=test_frac, stratify=y, random_state=seed)
    train, val = train_test_split(
        rest, test_size=val_frac / (1 - test_frac), stratify=y[rest], random_state=seed)
    return train, val, test


def make_encoder(frame: pd.DataFrame) -> ColumnTransformer:
    numeric = list(frame.select_dtypes(include="number").columns)
    categorical = [c for c in frame.columns if c not in numeric]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[np.argmax([f1_score(y, p >= t, zero_division=0) for t in grid])])


def evaluate(y_val, p_val, y_test, p_test) -> dict:
    threshold = best_threshold(y_val, p_val)  # chosen on validation only
    return {
        "val_pr_auc": float(average_precision_score(y_val, p_val)),
        "pr_auc": float(average_precision_score(y_test, p_test)),
        "roc_auc": float(roc_auc_score(y_test, p_test)),
        "f1": float(f1_score(y_test, p_test >= threshold)),
        "brier": float(brier_score_loss(y_test, p_test)),
        "threshold": threshold,
    }


def p95_ms(fn, runs: int = 200) -> float:
    """Single-account model inference time, excluding feature preparation."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(times, 95))


def run_benchmark(data: Dataset, out: Path, seed: int, val_frac: float, test_frac: float) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)

    train, val, test = split_indices(data.y, val_frac, test_frac, seed)
    y_train, y_val, y_test = data.y[train], data.y[val], data.y[test]
    everything = pd.concat([data.static, data.behaviour], axis=1)

    def encode(frame):
        encoder = make_encoder(frame).fit(frame.iloc[train])  # fit on train only
        matrices = [encoder.transform(frame.iloc[i]).astype(np.float32) for i in (train, val, test)]
        return encoder, matrices

    encoder, (x_train, x_val, x_test) = encode(everything)
    results = {}

    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, max_features="sqrt", random_state=seed, n_jobs=1),
    }
    for name, model in models.items():
        model.fit(x_train, y_train)
        results[name] = evaluate(y_val, model.predict_proba(x_val)[:, 1],
                                 y_test, model.predict_proba(x_test)[:, 1])
        results[name]["p95_ms"] = p95_ms(lambda: model.predict_proba(x_test[:1]))
        joblib.dump({"encoder": encoder, "model": model}, out / f"{name.lower().replace(' ', '_')}.joblib")

    static_encoder, static_matrices = encode(data.static)
    behaviour_encoder, behaviour_matrices = encode(data.behaviour)
    series = np.log1p(data.sequence)
    inputs = [
        [torch.from_numpy(static_matrices[k]), torch.from_numpy(series[i]),
         torch.from_numpy(behaviour_matrices[k])]
        for k, i in enumerate((train, val, test))
    ]
    net = train_fusion(inputs[0], y_train, inputs[1], y_val, seed)
    results["PyTorch Fusion Net"] = evaluate(y_val, predict(net, inputs[1]), y_test, predict(net, inputs[2]))
    one = [x[:1] for x in inputs[2]]
    results["PyTorch Fusion Net"]["p95_ms"] = p95_ms(lambda: predict(net, one))
    torch.save({"state_dict": net.state_dict()}, out / "fusion_net.pt")
    joblib.dump({"static": static_encoder, "behaviour": behaviour_encoder}, out / "fusion_encoders.joblib")

    # Ablation: how much do the behaviour features add?
    s_train, s_val, s_test = static_matrices
    plain = LogisticRegression(max_iter=3000, random_state=seed).fit(s_train, y_train)
    ablation = evaluate(y_val, plain.predict_proba(s_val)[:, 1], y_test, plain.predict_proba(s_test)[:, 1])

    report = {
        "seed": seed,
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "test_churn_rate": float(y_test.mean()),
        "selected_on_validation": max(results, key=lambda n: results[n]["val_pr_auc"]),
        "models": results,
        "ablation_logreg_without_behaviour": ablation,
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    (out / "benchmark.md").write_text(to_markdown(report))
    return report


def to_markdown(report: dict) -> str:
    lines = ["| Model | PR-AUC | ROC-AUC | F1 | Brier | p95 ms |", "|---|---|---|---|---|---|"]
    rows = dict(report["models"])
    rows["LogReg without behaviour features"] = report["ablation_logreg_without_behaviour"]
    for name, m in rows.items():
        speed = f"{m['p95_ms']:.2f}" if "p95_ms" in m else "-"
        lines.append(f"| {name} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | {m['f1']:.3f} "
                     f"| {m['brier']:.3f} | {speed} |")
    lines.append("")
    lines.append(f"Test churn rate (PR-AUC of random guessing): {report['test_churn_rate']:.3f}. "
                 f"Selected on validation PR-AUC: {report['selected_on_validation']}.")
    return "\n".join(lines) + "\n"


def main() -> None:
    settings = get_settings()
    report = run_benchmark(load_dataset(), ARTIFACTS, settings.seed, settings.val_frac, settings.test_frac)
    print(to_markdown(report))


if __name__ == "__main__":
    main()

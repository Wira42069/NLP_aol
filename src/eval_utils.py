"""Small, dependency-light evaluation helpers (unit-tested in tests/test_pipeline_units.py)."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Top-label ECE: weighted mean |accuracy - confidence| over equal-width confidence bins."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (confidence > lo) & (confidence <= hi) if lo > 0 else (confidence >= lo) & (confidence <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - confidence[m].mean())
    return float(ece)


def reliability_bins(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10):
    """(bin centre, accuracy, mean confidence, count) per non-empty bin, for reliability diagrams."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (confidence > lo) & (confidence <= hi) if lo > 0 else (confidence >= lo) & (confidence <= hi)
        if m.any():
            out.append(((lo + hi) / 2, correct[m].mean(), confidence[m].mean(), int(m.sum())))
    return out


def bootstrap_macro_f1(y_true, y_pred, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """95 % percentile bootstrap interval of Macro-F1 over test examples."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = [f1_score(y_true[idx], y_pred[idx], average="macro")
             for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def paired_bootstrap_delta(y_true, pred_a, pred_b, n_boot: int = 2000, seed: int = 42) -> dict:
    """Macro-F1(a) - Macro-F1(b) with a 95 % CI and the share of resamples where a does NOT beat b."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas.append(f1_score(y_true[idx], pred_a[idx], average="macro")
                      - f1_score(y_true[idx], pred_b[idx], average="macro"))
    deltas = np.array(deltas)
    return {"delta": float(f1_score(y_true, pred_a, average="macro") - f1_score(y_true, pred_b, average="macro")),
            "ci_low": float(np.percentile(deltas, 2.5)), "ci_high": float(np.percentile(deltas, 97.5)),
            "p_not_better": float((deltas <= 0).mean())}


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on the discordant pairs (a right & b wrong vs. a wrong & b right)."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b01, b10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = binomtest(b01, b01 + b10, 0.5).pvalue if (b01 + b10) else 1.0
    return {"a_right_b_wrong": b01, "a_wrong_b_right": b10, "p_value": float(p)}

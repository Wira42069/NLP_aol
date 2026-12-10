"""Power of the test-set comparison between the deployed model and fine-tuned IndoBERT (report section 7.2).

The McNemar test on the 525 test reviews gave p = 0.071 (IndoBERT right / deployed wrong: 72, the reverse:
51). A p-value above 0.05 does not mean "no difference"; it can also mean the test set is too small to see
one. This script asks: if the true difference were exactly the one observed, how often would a test set of
525 reviews reach p < 0.05? And how many test reviews would be needed for 80 % power?

Model: each review is discordant (one model right, the other wrong) with probability p_disc = 123 / 525;
a discordant review favours IndoBERT with probability q = 72 / 123. Simulations draw the discordant count
and the split from those binomials and run the same exact McNemar test (two-sided binomial test). The
closed-form approximation of Connor (1987) is reported next to the simulation as a check.

Output: results/power_analysis.json.   python src/power_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import RESULTS_DIR, SEED  # noqa: E402

ALPHA = 0.05


def exact_mcnemar_p(b: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Two-sided exact McNemar p-value for b 'wins' out of n discordant pairs (vectorised)."""
    k = np.minimum(b, n - b)
    return np.minimum(1.0, 2 * stats.binom.cdf(k, n, 0.5))


def simulated_power(n_reviews: int, p_disc: float, q: float, sims: int = 20000, seed: int = SEED) -> float:
    rng = np.random.default_rng(seed)
    n = rng.binomial(n_reviews, p_disc, size=sims)
    b = rng.binomial(n, q)
    return float((exact_mcnemar_p(b, np.maximum(n, 1)) < ALPHA).mean())


def connor_power(n_reviews: int, p_disc: float, q: float) -> float:
    """Connor (1987) normal approximation for McNemar's test."""
    p10, p01 = p_disc * q, p_disc * (1 - q)
    d, psi = p10 - p01, p10 + p01
    z_a = stats.norm.ppf(1 - ALPHA / 2)
    z = (np.sqrt(n_reviews) * abs(d) - z_a * np.sqrt(psi)) / np.sqrt(psi - d ** 2)
    return float(stats.norm.cdf(z))


def main() -> int:
    sig = pd.read_csv(RESULTS_DIR / "final_significance.csv").set_index("key").loc["indobert_base_finetuned"]
    n_test = len(pd.read_csv(RESULTS_DIR / "predictions_final_test.csv"))
    deployed_right, indobert_right = int(sig["mcnemar_a_right_b_wrong"]), int(sig["mcnemar_a_wrong_b_right"])
    disc = deployed_right + indobert_right
    p_disc, q = disc / n_test, indobert_right / disc

    power_now = simulated_power(n_test, p_disc, q)
    grid = list(range(500, 3001, 50))
    curve = [{"n_test": n, "power_simulated": round(simulated_power(n, p_disc, q, sims=10000), 3),
              "power_connor": round(connor_power(n, p_disc, q), 3)} for n in grid]
    n80 = next((c["n_test"] for c in curve if c["power_simulated"] >= 0.8), None)

    # Smallest accuracy difference this test set could detect with 80 % power (same discordance rate).
    mde = None
    for q_try in np.arange(0.5, 1.0, 0.005):
        if simulated_power(n_test, p_disc, float(q_try), sims=10000) >= 0.8:
            mde = round(float(p_disc * (2 * q_try - 1)), 4)
            break

    out = {
        "comparison": "deployed TF-IDF + LR vs fine-tuned IndoBERT, 525 test reviews, exact McNemar, alpha 0.05",
        "observed": {"n_test": n_test, "deployed_right_indobert_wrong": deployed_right,
                     "indobert_right_deployed_wrong": indobert_right, "discordant_rate": round(p_disc, 4),
                     "accuracy_difference": round((indobert_right - deployed_right) / n_test, 4),
                     "mcnemar_p": float(sig["mcnemar_p_value"])},
        "power_at_observed_effect": {"simulated": round(power_now, 3),
                                     "connor_1987": round(connor_power(n_test, p_disc, q), 3)},
        "n_test_for_80pct_power": n80,
        "minimum_detectable_accuracy_difference_80pct": mde,
        "curve": curve,
        "reading": ("If the true accuracy gap were the observed one, a 525-review test set would reach "
                    f"p < 0.05 only about {power_now:.0%} of the time; about {n80} test reviews would be needed "
                    f"for 80 % power. The non-significant p = {float(sig['mcnemar_p_value']):.3f} is therefore "
                    "inconclusive, not evidence that the two models are equal."),
    }
    (RESULTS_DIR / "power_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "curve"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

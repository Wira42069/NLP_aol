"""Error analysis of the deployed model (run after ``src/train_final.py``).

    python src/evaluate.py                    # all analyses below
    python src/evaluate.py --report-examples  # after hand-labelling results/errors.csv

1. Confusion pairs           which emotions are mistaken for which (test set)
2. Linguistic phenomena      transparent regex detectors (negation, contrast, slang, code-switching,
                             lost emoji "??", length...) -> error rate WITH vs WITHOUT the phenomenon,
                             with Fisher's exact test, so error *patterns* are backed by numbers
3. Confidence bands          accuracy per confidence band + risk/coverage curve: how much can a seller
                             trust a "high confidence" prediction? (the app shows these numbers)
4. Label-noise audit         train+val reviews where the out-of-fold model is confident but disagrees
                             with the gold label -> candidates for annotation errors (to check by hand)
5. Behavioural tests         CheckList-style probes from data/behavioral_tests.csv (MFT / INV / DIR)
6. Manual error sample       40 test errors, stratified over the true class, pre-tagged with the
                             detected phenomena; the error_category column is left for HUMAN labelling

Outputs: results/error_confusion_pairs.csv, error_phenomena.csv, fig_error_phenomena.png,
confidence_bands.csv, fig_risk_coverage.png, label_noise_candidates.csv, behavioral_tests_results.csv,
behavioral_summary.csv, errors.csv (+ report_examples.md with --report-examples), error_summary.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import EMOTIONS  # noqa: E402
from preprocess import FALLBACK_SLANG  # noqa: E402

RESULTS_DIR = ROOT / "results"
NEGATIVE = {"anger", "fear", "sadness"}
ERROR_CATEGORIES = ["Sarcasm/Irony", "Ambiguous/Multi-Emotion", "Slang/Spelling Outliers", "Negation",
                    "Annotation Noise", "Domain-specific/Rare words", "Other"]

_ENGLISH = {"good", "nice", "great", "recommended", "recomended", "recommend", "highly", "thanks", "thank", "very",
            "best", "quality", "worth", "love", "like", "overall", "product", "item", "really", "amazing", "perfect",
            "bad", "poor", "slow", "fast", "response", "the", "and", "is", "not", "so", "you", "but", "happy",
            "disappointed", "broken", "original", "seller", "packing", "delivery"}
_LOANWORDS_COMMON_IN_ID = {"seller", "packing", "original", "fast", "response"}  # too common to signal switching
_ENGLISH -= _LOANWORDS_COMMON_IN_ID

PHENOMENA = {
    "negation": re.compile(r"\b(tidak|tdk|gak|ga|g|nggak|ngga|enggak|engga|gk|bukan|belum|blm|jangan|jgn|tak|kurang)\b"),
    "contrast (tapi/namun/padahal...)": re.compile(r"\b(tapi|tetapi|tp|namun|sayangnya|padahal|cuma|walaupun|meskipun|walau)\b"),
    "slang / abbreviation": re.compile(r"\b(" + "|".join(map(re.escape, sorted(FALLBACK_SLANG, key=len, reverse=True))) + r")\b"),
    "elongated word (bagusss)": re.compile(r"([a-z])\1{2,}"),
    "lost emoji (??)": re.compile(r"\?\?"),
    "intensifier (banget/sangat/parah)": re.compile(r"\b(banget|bgt|sangat|sekali|parah|bener|super|amat)\b"),
}


def detect(text: str) -> dict[str, bool]:
    t = str(text).lower()
    toks = re.findall(r"[a-z]+", t)
    flags = {name: bool(p.search(t)) for name, p in PHENOMENA.items()}
    flags["code-switching (English)"] = sum(w in _ENGLISH for w in toks) >= 2
    flags["long review (>40 words)"] = len(t.split()) > 40
    flags["very short (<=3 words)"] = len(t.split()) <= 3
    return flags


# --------------------------------------------------------------------------- #
def confusion_pairs(pred: pd.DataFrame) -> pd.DataFrame:
    err = pred[pred["true"] != pred["pred"]]
    pairs = err.groupby(["true", "pred"]).size().rename("errors").reset_index()
    pairs["share_of_all_errors"] = (pairs["errors"] / len(err)).round(4)
    pairs["same_polarity"] = [(a in NEGATIVE) == (b in NEGATIVE) for a, b in zip(pairs["true"], pairs["pred"])]
    return pairs.sort_values("errors", ascending=False)


def phenomena_table(pred: pd.DataFrame) -> pd.DataFrame:
    flags = pd.DataFrame([detect(t) for t in pred["text"]])
    wrong = (pred["true"] != pred["pred"]).to_numpy()
    rows = []
    for col in flags.columns:
        has = flags[col].to_numpy()
        if has.sum() == 0:
            continue
        a, b = int((wrong & has).sum()), int((~wrong & has).sum())
        c, d = int((wrong & ~has).sum()), int((~wrong & ~has).sum())
        _, p = fisher_exact([[a, b], [c, d]])
        rows.append({"phenomenon": col, "n_reviews": int(has.sum()), "share_of_test": round(has.mean(), 4),
                     "error_rate_with": round(a / max(a + b, 1), 4), "error_rate_without": round(c / max(c + d, 1), 4),
                     "relative_risk": round((a / max(a + b, 1)) / max(c / max(c + d, 1), 1e-9), 2),
                     "fisher_p": round(float(p), 4)})
    return pd.DataFrame(rows).sort_values("relative_risk", ascending=False)


def confidence_bands(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sys.path.insert(0, str(ROOT / "src"))
    from inference import BANDS

    correct = (pred["true"] == pred["pred"]).to_numpy()
    conf = pred["confidence"].to_numpy()
    rows = []
    for lo, hi, name in BANDS:
        m = (conf >= lo) & (conf < hi)
        rows.append({"band": name, "confidence_range": f"[{lo:.1f}, {min(hi, 1.0):.1f})", "n": int(m.sum()),
                     "share_of_test": round(m.mean(), 4), "accuracy": round(correct[m].mean(), 4) if m.any() else None})
    order = np.argsort(-conf)
    cov = np.arange(1, len(conf) + 1) / len(conf)
    acc = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    curve = pd.DataFrame({"coverage": cov, "accuracy_of_most_confident": acc, "threshold": conf[order]})
    return pd.DataFrame(rows), curve


def label_noise_candidates(min_conf: float = 0.75) -> pd.DataFrame:
    p = RESULTS_DIR / "oof_predictions_trainval.csv"
    if not p.exists():
        return pd.DataFrame()
    oof = pd.read_csv(p)
    cand = oof[(oof["pred"] != oof["true"]) & (oof["confidence"] >= min_conf)].copy()
    cand = cand.sort_values("prob_true").head(40)
    cand["human_verdict (label wrong / model wrong / unsure)"] = ""
    return cand


def behavioural_tests() -> tuple[pd.DataFrame, pd.DataFrame]:
    from inference import load_analyzer

    tests = pd.read_csv(ROOT / "data" / "behavioral_tests.csv")
    an = load_analyzer()

    def emo(t):
        return an.labels[int(an.predict_proba([t])[0].argmax())]

    rows = []
    for _, r in tests.iterrows():
        ea = emo(r["text_a"])
        eb = emo(r["text_b"]) if isinstance(r["text_b"], str) and r["text_b"] else ""
        pa, pb = ("negative" if ea in NEGATIVE else "positive"), ("negative" if eb in NEGATIVE else "positive")
        exp = r["expectation"]
        if r["test_type"] == "MFT":
            ok = (ea == exp) if exp in EMOTIONS else (pa == exp)
        elif exp == "same_emotion":
            ok = ea == eb
        elif exp == "same_polarity":
            ok = pa == pb
        elif exp == "positive_to_negative":
            ok = pa == "positive" and pb == "negative"
        else:
            raise ValueError(exp)
        rows.append({**r.drop("author_note").to_dict(), "pred_a": ea, "pred_b": eb, "passed": bool(ok)})
    res = pd.DataFrame(rows)
    summ = res.groupby(["capability", "test_type"]).agg(tests=("passed", "size"), passed=("passed", "sum")).reset_index()
    summ["pass_rate"] = (summ["passed"] / summ["tests"]).round(3)
    return res, summ


def error_sample(pred: pd.DataFrame, n: int = 40, seed: int = 42) -> pd.DataFrame:
    """Round-robin over true classes so every emotion is represented in the hand-labelled sample."""
    err = pred[pred["true"] != pred["pred"]].sample(frac=1.0, random_state=seed)
    groups = [g for _, g in err.groupby("true")]
    picked, i = [], 0
    while len(picked) < min(n, len(err)):
        g = groups[i % len(groups)]
        k = i // len(groups)
        if k < len(g):
            picked.append(g.iloc[k])
        i += 1
        if i > 10 * n:
            break
    s = pd.DataFrame(picked)
    tags = [", ".join(k for k, v in detect(t).items() if v) for t in s["text"]]
    return pd.DataFrame({
        "id": s["id"], "text": s["text"], "true_emotion": s["true"], "predicted_emotion": s["pred"],
        "confidence": s["confidence"], "second_choice": s["second"], "auto_detected_phenomena": tags,
        "error_category": "", "human_notes": "",
    })


def plot_figures(phen: pd.DataFrame, curve: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ph = phen.sort_values("error_rate_with")
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(ph) + 1.2))
    y = np.arange(len(ph))
    ax.barh(y, ph["error_rate_with"], color=["#d6336c" if p < 0.05 else "#9ca3af" for p in ph["fisher_p"]],
            height=0.6, label="error rate when present")
    ax.scatter(ph["error_rate_without"], y, color="#111827", zorder=3, s=14, label="error rate when absent")
    ax.set_yticks(y, [f"{n} (n={k})" for n, k in zip(ph["phenomenon"], ph["n_reviews"])], fontsize=8)
    ax.set_xlabel("Test error rate (pink = Fisher p < 0.05)")
    ax.legend(fontsize=7, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_error_phenomena.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.plot(curve["coverage"] * 100, curve["accuracy_of_most_confident"], color="#2a78d6")
    ax.axhline(curve["accuracy_of_most_confident"].iloc[-1], ls="--", color="#9ca3af", lw=1)
    ax.set_xlabel("% of reviews auto-labelled (most confident first)")
    ax.set_ylabel("Accuracy on those reviews")
    ax.set_title("Risk / coverage: trust high-confidence predictions", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_risk_coverage.png", dpi=180)
    plt.close(fig)


def format_report_examples() -> None:
    errors_path = RESULTS_DIR / "errors.csv"
    df = pd.read_csv(errors_path)
    annotated = df[df["error_category"].notna() & (df["error_category"].astype(str).str.strip() != "")]
    if annotated.empty:
        print("No manual annotations found in results/errors.csv - fill `error_category` first "
              f"(one of {ERROR_CATEGORIES}).")
        return
    counts = annotated["error_category"].value_counts()
    (RESULTS_DIR / "error_category_counts.json").write_text(json.dumps(counts.to_dict(), indent=2), encoding="utf-8")
    lines = ["## Error Analysis Examples (hand-labelled)\n"]
    for cat, group in annotated.groupby("error_category"):
        lines.append(f"### {cat} ({len(group)} of {len(annotated)} labelled errors)\n")
        for _, row in group.head(3).iterrows():
            lines.append(f"- **Review:** \"{row['text']}\"")
            lines.append(f"  - **True:** {row['true_emotion']} | **Predicted:** {row['predicted_emotion']} "
                         f"({row['confidence']:.0%})")
            if pd.notna(row.get("human_notes")) and str(row.get("human_notes")).strip():
                lines.append(f"  - **Notes:** {row['human_notes']}")
            lines.append("")
    (RESULTS_DIR / "report_examples.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote results/report_examples.md and results/error_category_counts.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report-examples", action="store_true")
    args = ap.parse_args(argv)
    if args.report_examples:
        format_report_examples()
        return 0

    pred = pd.read_csv(RESULTS_DIR / "predictions_final_test.csv")
    pairs = confusion_pairs(pred)
    pairs.to_csv(RESULTS_DIR / "error_confusion_pairs.csv", index=False)
    phen = phenomena_table(pred)
    phen.to_csv(RESULTS_DIR / "error_phenomena.csv", index=False)
    bands, curve = confidence_bands(pred)
    bands.to_csv(RESULTS_DIR / "confidence_bands.csv", index=False)
    curve.to_csv(RESULTS_DIR / "risk_coverage.csv", index=False)
    plot_figures(phen, curve)
    noise = label_noise_candidates()
    noise.to_csv(RESULTS_DIR / "label_noise_candidates.csv", index=False)
    bt, bt_summary = behavioural_tests()
    bt.to_csv(RESULTS_DIR / "behavioral_tests_results.csv", index=False)
    bt_summary.to_csv(RESULTS_DIR / "behavioral_summary.csv", index=False)

    errors_path = RESULTS_DIR / "errors.csv"
    keep_existing = errors_path.exists() and "auto_detected_phenomena" in pd.read_csv(errors_path, nrows=1).columns \
        and pd.read_csv(errors_path)["error_category"].notna().any()
    if keep_existing:
        print("results/errors.csv already has human labels - not overwritten.")
    else:
        error_sample(pred).to_csv(errors_path, index=False)

    wrong = pred["true"] != pred["pred"]
    same_pol = pairs.loc[pairs["same_polarity"], "errors"].sum()
    oof = RESULTS_DIR / "oof_predictions_trainval.csv"
    n_conf_disagree = int(((lambda o: ((o["pred"] != o["true"]) & (o["confidence"] >= 0.75)).sum())(pd.read_csv(oof)))
                          if oof.exists() else 0)
    summary = {
        "test_reviews": int(len(pred)), "test_errors": int(wrong.sum()),
        "errors_within_same_polarity": int(same_pol),
        "share_errors_within_same_polarity": round(float(same_pol / max(wrong.sum(), 1)), 4),
        "polarity_accuracy": round(float(((pred["true"].isin(NEGATIVE)) == (pred["pred"].isin(NEGATIVE))).mean()), 4),
        "top_confusions": pairs.head(5)[["true", "pred", "errors"]].to_dict("records"),
        "oof_confident_disagreements_(conf>=0.75)": n_conf_disagree,
        "behavioural_pass_rate_overall": round(float(bt["passed"].mean()), 4),
    }
    (RESULTS_DIR / "error_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\nPhenomena:\n" + phen.to_string(index=False))
    print("\nConfidence bands:\n" + bands.to_string(index=False))
    print("\nBehavioural tests:\n" + bt_summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

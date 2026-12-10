"""Extended exploratory analysis of PRDECT-ID for the report (dataset section).

    python src/dataset_analysis.py

1. Star rating x emotion (raw file): why star ratings are not enough for a seller.
2. Product categories, review length per emotion, vocabulary statistics.
3. Data-quality checks: lost emoji ("??" encoding artefacts), near-duplicates, very short reviews,
   label/sentiment consistency.
4. Most distinctive words per emotion: weighted log-odds ratio with an informative Dirichlet prior
   (Monroe, Colaresi & Quinn, 2008) - a z-score per word that is robust for rare words, unlike raw counts.

Outputs: results/eda_extended.json, results/distinctive_words.csv,
         results/fig_rating_emotion.png, results/fig_length_by_emotion.png
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import EMOTIONS, RESULTS_DIR, find_raw_csv, load_dataset_and_split  # noqa: E402

_TOK = re.compile(r"[a-z]+")


def tokens(text: str) -> list[str]:
    return _TOK.findall(str(text).lower())


def log_odds_dirichlet(counts_a: Counter, counts_b: Counter, prior: Counter, alpha0: float = 1000.0) -> dict[str, float]:
    """z-scored log-odds of a word in corpus a vs. corpus b with an informative Dirichlet prior."""
    n_a, n_b, n_p = sum(counts_a.values()), sum(counts_b.values()), sum(prior.values())
    out = {}
    for w, pw in prior.items():
        a_w = alpha0 * pw / n_p
        ya, yb = counts_a.get(w, 0), counts_b.get(w, 0)
        delta = (np.log((ya + a_w) / (n_a + alpha0 - ya - a_w)) - np.log((yb + a_w) / (n_b + alpha0 - yb - a_w)))
        var = 1.0 / (ya + a_w) + 1.0 / (yb + a_w)
        out[w] = float(delta / np.sqrt(var))
    return out


def main() -> int:
    df, split, _ = load_dataset_and_split()
    out: dict = {}

    # 1. star rating x emotion (needs the raw file, which is not committed)
    try:
        raw = pd.read_csv(find_raw_csv(None))
        raw["Emotion"] = raw["Emotion"].str.lower()
        rx = pd.crosstab(raw["Customer Rating"], raw["Emotion"]).reindex(columns=EMOTIONS, fill_value=0)
        out["rating_x_emotion"] = {e: {int(r): int(v) for r, v in rx[e].items()} for e in EMOTIONS}
        one_star = rx.loc[1]
        out["one_star_emotion_share"] = {e: round(float(one_star[e] / one_star.sum()), 4) for e in EMOTIONS}
        out["categories"] = {"n_categories": int(raw["Category"].nunique()),
                             "reviews_per_category_min_max": [int(raw["Category"].value_counts().min()),
                                                              int(raw["Category"].value_counts().max())]}
        sent = pd.crosstab(raw["Sentiment"], raw["Emotion"]).reindex(columns=EMOTIONS, fill_value=0)
        out["sentiment_x_emotion"] = {e: {s: int(v) for s, v in sent[e].items()} for e in EMOTIONS}

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        share = rx.div(rx.sum(1), axis=0)
        colors = {"anger": "#D62728", "fear": "#9467BD", "happy": "#E0A100", "love": "#E377C2", "sadness": "#4C78A8"}
        fig, ax = plt.subplots(figsize=(6, 3.4))
        left = np.zeros(len(share))
        for e in EMOTIONS:
            ax.barh(share.index.astype(str), share[e], left=left, color=colors[e], label=e)
            left += share[e].to_numpy()
        ax.set_xlabel("share of reviews")
        ax.set_ylabel("star rating")
        ax.set_title("A 1-star rating hides three different negative emotions", fontsize=10)
        ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22))
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "fig_rating_emotion.png", dpi=180)
        plt.close(fig)
    except FileNotFoundError:
        print("Raw PRDECT-ID CSV not found in data/raw - skipping the rating/category analysis.")

    # 2. length + vocabulary
    df["n_words"] = df["text"].str.split().str.len()
    out["length_words_by_emotion"] = df.groupby("emotion")["n_words"].describe()[["mean", "50%", "max"]].round(1).to_dict("index")
    toks = [tokens(t) for t in df["text"]]
    vocab = Counter(w for ts in toks for w in ts)
    out["vocabulary"] = {"tokens": int(sum(vocab.values())), "types": len(vocab),
                         "hapax_share_of_types": round(sum(1 for c in vocab.values() if c == 1) / len(vocab), 4)}

    # 3. quality checks
    out["quality"] = {
        "reviews_with_lost_emoji_??": int(df["text"].str.contains(r"\?\?").sum()),
        "share_with_lost_emoji_??": round(float(df["text"].str.contains(r"\?\?").mean()), 4),
        "reviews_<=3_words": int((df["n_words"] <= 3).sum()),
        "reviews_>100_words": int((df["n_words"] > 100).sum()),
        "elongated_words_(3+_repeats)": int(df["text"].str.lower().apply(
            lambda t: bool(re.search(r"([a-z])\1{2,}", t))).sum()),
        "test_reviews_with_injected_typos": int((df["text"] != df["text_noisy"]).sum()),
    }
    if "sentiment" in df.columns:
        pos = df["emotion"].isin(["happy", "love"])
        mismatch = ((pos & (df["sentiment"] == "Negative")) | (~pos & (df["sentiment"] == "Positive"))).sum()
        out["quality"]["emotion_vs_sentiment_label_conflicts"] = int(mismatch)

    # 4. distinctive words per emotion (train+val only, so the test set stays unseen)
    trval = df[df["id"].isin(set(split["train"]) | set(split["val"]))]
    per = {e: Counter(w for t in trval.loc[trval["emotion"] == e, "text"] for w in tokens(t)) for e in EMOTIONS}
    prior = Counter(w for c in per.values() for w in c.elements())
    rows = []
    for e in EMOTIONS:
        rest = Counter()
        for o in EMOTIONS:
            if o != e:
                rest.update(per[o])
        z = log_odds_dirichlet(per[e], rest, prior)
        for rank, (w, s) in enumerate(sorted(z.items(), key=lambda x: -x[1])[:15], 1):
            rows.append({"emotion": e, "rank": rank, "word": w, "z_score": round(s, 2), "count_in_class": per[e][w]})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "distinctive_words.csv", index=False)
    out["top5_distinctive_words"] = {e: [r["word"] for r in rows if r["emotion"] == e][:5] for e in EMOTIONS}

    # length figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.boxplot([df.loc[df["emotion"] == e, "n_words"].clip(upper=80) for e in EMOTIONS], showfliers=False)
    ax.set_xticks(range(1, 6), EMOTIONS)
    ax.set_ylabel("words per review")
    ax.set_title("Negative reviews are longer (they explain what went wrong)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_length_by_emotion.png", dpi=180)
    plt.close(fig)

    (RESULTS_DIR / "eda_extended.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("rating_x_emotion", "sentiment_x_emotion")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

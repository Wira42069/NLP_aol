"""Two follow-up 5-fold CV checks run after the main search (same folds, same train+val data).

E1b  Slang dictionary size. E1 in ``experiments.py`` normalised slang with the 51-entry built-in list.
     This re-runs the slang presets with the ~15k-entry new_kamusalay lexicon, both under E1's own
     setting (word 1-2-gram TF-IDF + LogReg) and under the deployed feature/model setting, to check
     whether "slang normalisation does not help" was only an artefact of the tiny dictionary.

E8   Negation scope. Words after a negator ("tidak bagus", "gak sesuai") are rewritten as NEG_<word>
     for up to three tokens, stopping at punctuation or a contrast word. Variants: marking only the word
     n-gram branch, marking both branches, or adding NEG_ tokens next to the originals.

The test set is not used. Results go to results/extra_experiments_cv.csv (+ _folds.csv); the main
experiment files are left alone. Each variant is compared with the deployed configuration
(raw | word_char | logreg(C=1, cw=balanced), CV 0.6342) by a paired t-test over the 5 folds; with 5
folds that test has little power, so a variant would only be adopted if its mean is clearly higher.

    python src/extra_experiments.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import RESULTS_DIR, load_dataset_and_split  # noqa: E402
from experiments import Config, Runner, make_features  # noqa: E402
from preprocess import NEGATIONS, TextNormalizer  # noqa: E402

NEG_SCOPE = 3
CONTRAST = {"tapi", "tp", "tetapi", "namun", "but", "cuma", "cuman", "hanya", "sayang", "sayangnya", "walaupun",
            "meskipun", "padahal"}
# "kurang" is a negator in NEGATIONS but "kurang lebih" is an idiom; small enough to ignore.
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def mark_negation(text: str, mode: str = "replace", scope: int = NEG_SCOPE) -> str:
    """Prefix up to ``scope`` words after a negator with NEG_. ``mode="append"`` keeps the originals."""
    out: list[str] = []
    left = 0
    for tok in _TOKEN_RE.findall(str(text).lower()):
        if not (tok[0].isalnum() or tok[0] == "_"):
            left = 0
            out.append(tok)
            continue
        if tok in NEGATIONS:
            left = scope
            out.append(tok)
            continue
        if tok in CONTRAST:
            left = 0
        if left > 0:
            left -= 1
            out.extend([tok, "NEG_" + tok] if mode == "append" else ["NEG_" + tok])
        else:
            out.append(tok)
    return " ".join(out)


def _neg_replace(s: str) -> str:
    return mark_negation(s, "replace")


def _neg_append(s: str) -> str:
    return mark_negation(s, "append")


def word_char_neg(word_pre=None, char_pre=None) -> FeatureUnion:
    """The deployed word 1-2 + char_wb 3-5 TF-IDF union, with optional preprocessors per branch.

    TfidfVectorizer's ``preprocessor`` replaces its lowercasing step, so the marker lowercases itself.
    """
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=word_pre)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                 preprocessor=char_pre)),
    ])


def pipe_factory(steps_fn):
    def fp(tr, va):
        pipe = Pipeline(steps_fn())
        pipe.fit(tr["text"].tolist(), tr["emotion"])
        return pipe.predict(va["text"].tolist())
    return fp


def main() -> int:
    df, split, _ = load_dataset_and_split()
    df = df[df["id"].isin(set(split["train"]) | set(split["val"]))].reset_index(drop=True)
    R = Runner(df, split["cv_folds"])
    print(f"5-fold CV on {len(df)} train+val reviews (test set untouched)\n")

    final = Config(preset="raw", features="word_char", model="logreg", C=1.0, class_weight="balanced")
    e1cfg = dict(model="logreg", C=1.0, class_weight=None)
    lr = lambda C=1.0, cw=None: LogisticRegression(C=C, class_weight=cw, max_iter=3000)  # noqa: E731

    # references (re-used from the main search's cache when available)
    R.run_cfg("REF", "deployed: raw | word_char | LR(C=1, balanced)", final)
    R.run_cfg("REF", "E1 setting: raw | tfidf_12 | LR(C=1)", Config(preset="raw", features="tfidf_12", **e1cfg))

    # E1b -----------------------------------------------------------------------------------------
    for preset in ["cleaned_slang", "cleaned_slang_stopwords"]:
        R.run_cfg("E1b", f"tfidf_12 | {preset} | builtin 51-entry slang",
                  Config(preset=preset, features="tfidf_12", **e1cfg))
        R.run("E1b", f"tfidf_12 | {preset} | kamusalay 15k slang",
              pipe_factory(lambda p=preset: [("normalise", TextNormalizer(p, "kamusalay")),
                                             ("features", make_features("tfidf_12")), ("clf", lr())]),
              note="E1 setting with the large dictionary")
    R.run_cfg("E1b", "word_char | cleaned_slang | builtin 51-entry slang",
              Config(preset="cleaned_slang", features="word_char", model="logreg", C=1.0, class_weight="balanced"))
    R.run("E1b", "word_char | cleaned_slang | kamusalay 15k slang",
          pipe_factory(lambda: [("normalise", TextNormalizer("cleaned_slang", "kamusalay")),
                                ("features", make_features("word_char")), ("clf", lr(1.0, "balanced"))]),
          note="deployed features/model with the large dictionary")
    R.run("E1b", "word_char | kamusalay slang on word branch only (char on raw)",
          pipe_factory(lambda: [("features", FeatureUnion([
              ("word", Pipeline([("n", TextNormalizer("cleaned_slang", "kamusalay")),
                                 ("v", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True))])),
              ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
          ])), ("clf", lr(1.0, "balanced"))]),
          note="char n-grams keep the raw text")

    # E8 ------------------------------------------------------------------------------------------
    R.run("E8", f"NEG_ scope {NEG_SCOPE}, word branch only (replace)",
          pipe_factory(lambda: [("features", word_char_neg(word_pre=_neg_replace)), ("clf", lr(1.0, "balanced"))]))
    R.run("E8", f"NEG_ scope {NEG_SCOPE}, word branch only (append)",
          pipe_factory(lambda: [("features", word_char_neg(word_pre=_neg_append)), ("clf", lr(1.0, "balanced"))]))
    R.run("E8", f"NEG_ scope {NEG_SCOPE}, both branches (replace)",
          pipe_factory(lambda: [("features", word_char_neg(_neg_replace, _neg_replace)),
                                ("clf", lr(1.0, "balanced"))]))

    res = pd.DataFrame(R.rows)
    folds = pd.DataFrame(R.fold_rows)
    ref = folds[folds["condition"].str.startswith("deployed")].sort_values("fold")["macro_f1"].to_numpy()
    e1ref = folds[folds["condition"].str.startswith("E1 setting")].sort_values("fold")["macro_f1"].to_numpy()
    deltas, pvals = [], []
    for _, row in res.iterrows():
        f = folds[folds["condition"] == row["condition"]].sort_values("fold")["macro_f1"].to_numpy()
        base = e1ref if row["condition"].startswith("tfidf_12") else ref
        if row["experiment"] == "REF" or np.allclose(f, base):
            deltas.append(np.nan), pvals.append(np.nan)
            continue
        deltas.append(round(float((f - base).mean()), 4))
        pvals.append(round(float(stats.ttest_rel(f, base).pvalue), 4))
    res["delta_vs_reference"] = deltas
    res["paired_t_p"] = pvals
    res["reference"] = ["" if e == "REF" else ("E1 setting (raw tfidf_12)" if c.startswith("tfidf_12") else "deployed")
                        for e, c in zip(res["experiment"], res["condition"])]
    res.to_csv(RESULTS_DIR / "extra_experiments_cv.csv", index=False)
    folds.to_csv(RESULTS_DIR / "extra_experiments_cv_folds.csv", index=False)
    pd.set_option("display.width", 200)
    print(res[["experiment", "condition", "macro_f1_mean", "macro_f1_std", "delta_vs_reference", "paired_t_p"]]
          .to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

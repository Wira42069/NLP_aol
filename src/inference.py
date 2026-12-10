"""Inference layer used by the Streamlit app (and by the tests).

    from inference import load_analyzer
    an = load_analyzer()
    an.analyse("Pengiriman cepat tapi barangnya rusak")

What it returns for one review
------------------------------
* emotion probabilities from the deployed model (``models/emotion_model.joblib``; chosen by 5-fold CV in
  ``src/experiments.py`` and trained in ``src/train_final.py``) - a single-label softmax over 5 emotions;
* a confidence band (low / medium / high) and the accuracy the model actually achieved on held-out test
  reviews in that band (``results/confidence_bands.csv``), so a seller knows how far to trust it;
* a "mixed / uncertain" flag when the top two emotions are close;
* word-level evidence: each token's contribution to the predicted emotion. For a linear model the class
  score is a sum over features, so contributions are exact: word unigrams/bigrams are credited to their
  words and character n-grams are shared among the words that contain them;
* clause-level aspects (``src/aspects.py``) with an emotion predicted for every clause.

No FastText / Hugging Face download is needed at runtime; the model file is a few MB.
"""
from __future__ import annotations

import json
import re
import sys
from functools import cached_property
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aspects import NO_ASPECT, analyse_review  # noqa: E402

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
EMOTIONS = ["anger", "fear", "happy", "love", "sadness"]
NEGATIVE = ("anger", "fear", "sadness")
POSITIVE = ("happy", "love")
MIXED_MARGIN = 0.15          # top-1 minus top-2 probability below this -> "mixed / uncertain"
BANDS = [(0.0, 0.5, "low"), (0.5, 0.7, "medium"), (0.7, 1.01, "high")]
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def has_words(text: str) -> bool:
    """True if the text contains at least one letter (emoji/punctuation/number-only reviews have none)."""
    return any(ch.isalpha() for ch in str(text))


def confidence_band(p: float) -> str:
    for lo, hi, name in BANDS:
        if lo <= p < hi:
            return name
    return "high"


class EmotionAnalyzer:
    def __init__(self, models_dir: Path = MODELS_DIR, results_dir: Path = RESULTS_DIR):
        self.pipe = joblib.load(models_dir / "emotion_model.joblib")
        meta_path = models_dir / "emotion_model_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        classes = list(self.pipe.classes_)
        self._order = [classes.index(e) for e in EMOTIONS]
        self.labels = EMOTIONS
        bands_path = results_dir / "confidence_bands.csv"
        self.band_accuracy = (pd.read_csv(bands_path).set_index("band")["accuracy"].to_dict()
                              if bands_path.exists() else {})

    # ------------------------------------------------------------------ core
    def predict_proba(self, texts: list[str], progress: Callable[[float], None] | None = None) -> np.ndarray:
        texts = [str(t) for t in texts]
        out, step = [], 256
        for i in range(0, len(texts), step):
            out.append(self.pipe.predict_proba(texts[i:i + step])[:, self._order])
            if progress:
                progress(min(1.0, (i + step) / max(len(texts), 1)))
        return np.vstack(out) if out else np.zeros((0, len(EMOTIONS)))

    # --------------------------------------------------------- explanations
    @cached_property
    def _linear(self):
        """(normaliser or None, feature extractor, centred weight matrix in EMOTIONS order, names) or None."""
        steps = dict(self.pipe.named_steps)
        feats, clf = steps["features"], steps["clf"]
        if hasattr(clf, "calibrated_classifiers_"):                       # Platt-scaled margin classifier
            W = np.mean([cc.estimator.coef_ for cc in clf.calibrated_classifiers_], axis=0)
            classes = list(clf.classes_)
        elif hasattr(clf, "coef_"):                                         # logistic regression / linear SVM
            W, classes = clf.coef_, list(clf.classes_)
        elif hasattr(clf, "feature_log_prob_"):                             # naive Bayes
            W, classes = clf.feature_log_prob_, list(clf.classes_)
        else:
            return None
        W = np.asarray(W)[[classes.index(e) for e in EMOTIONS]]
        W = W - W.mean(axis=0, keepdims=True)  # softmax is shift-invariant: score relative to other classes
        # which features are character n-grams? (decided from the vectorizer settings, not from the names)
        parts = feats.transformer_list if hasattr(feats, "transformer_list") else [("", feats)]
        is_char, names = [], []
        for pname, vec in parts:
            fn = vec.get_feature_names_out()
            names.extend(fn)
            is_char.extend([str(vec.analyzer).startswith("char")] * len(fn))
        return steps.get("normalise"), feats, W, np.asarray(names), np.asarray(is_char)

    @cached_property
    def _word_tokenizer(self):
        """(preprocessor, tokenizer) of the word n-gram vectorizer, or None if the model has none."""
        feats = dict(self.pipe.named_steps)["features"]
        parts = feats.transformer_list if hasattr(feats, "transformer_list") else [("", feats)]
        for _, vec in parts:
            if not str(vec.analyzer).startswith("char") and hasattr(vec, "build_tokenizer"):
                return vec.build_preprocessor(), vec.build_tokenizer()
        return None

    def model_text(self, text: str) -> str:
        """The text exactly as the classifier sees it (after the selected normalisation)."""
        lin = self._linear
        norm = lin[0] if lin else self.pipe.named_steps.get("normalise")
        return norm.transform([text])[0] if norm is not None else str(text)

    def explain(self, text: str, emotion: str | None = None, top_k: int = 8) -> dict:
        """Token contributions toward ``emotion`` (default: the predicted one).

        Returns {"emotion", "tokens": [(token, score)], "top_features": [(feature, score)]}; scores are in
        log-odds units relative to the average class, positive = pushes toward the emotion.
        """
        lin = self._linear
        if lin is None:
            return {"emotion": emotion, "tokens": [], "top_features": [], "available": False}
        norm, feats, W, names, is_char = lin
        seen = norm.transform([text])[0] if norm is not None else str(text)
        X = feats.transform([seen]).tocsr()
        if emotion is None:
            emotion = EMOTIONS[int(self.predict_proba([text])[0].argmax())]
        k = EMOTIONS.index(emotion)
        idx, vals = X.indices, X.data
        contrib = vals * W[k, idx]

        tokens = seen.lower().split()                      # whitespace tokens, as char_wb sees them
        subwords = [set(_TOKEN_RE.findall(t)) for t in tokens]
        # the word sequence exactly as the word vectorizer builds its n-grams, with the whitespace token
        # each word came from (a word vectorizer never joins words across whitespace, so per-token is exact)
        wseq: list[tuple[str, int]] = []
        if self._word_tokenizer is not None:
            pre, tok = self._word_tokenizer
            for i, t in enumerate(tokens):
                wseq.extend((w, i) for w in tok(pre(t)))
        words_only = [w for w, _ in wseq]
        scores = np.zeros(len(tokens))
        for j, c in zip(idx, contrib):
            feat = names[j]
            if is_char[j]:
                owners = [i for i, t in enumerate(tokens) if feat in f" {t} "]
            else:
                # a word n-gram belongs only to the n adjacent words that form it, at every place it occurs
                gram = feat.split(" ")
                n = len(gram)
                owners = [wseq[p + q][1] for p in range(len(words_only) - n + 1)
                          if words_only[p:p + n] == gram for q in range(n)]
                if not owners:  # fallback (should not happen): any token containing one of its words
                    owners = [i for i, sw in enumerate(subwords) if sw & set(gram)]
            for i in owners:
                scores[i] += c / len(owners)
        top = sorted(zip(names[idx], contrib), key=lambda x: -abs(x[1]))[:top_k]
        return {"emotion": emotion, "tokens": list(zip(tokens, scores.round(4))),
                "top_features": [(str(n), round(float(v), 4)) for n, v in top], "available": True}

    # ------------------------------------------------------------- analysis
    def analyse(self, text: str, explain: bool = True) -> dict:
        probs = self.predict_proba([text])[0]
        order = np.argsort(probs)[::-1]
        top, second = EMOTIONS[order[0]], EMOTIONS[order[1]]
        conf = float(probs[order[0]])
        margin = conf - float(probs[order[1]])
        band = confidence_band(conf)
        clauses = analyse_review(text)
        cprobs = self.predict_proba([c["clause"] for c in clauses]) if len(clauses) > 1 else probs[None, :]
        for c, p in zip(clauses, cprobs):
            c["emotion"] = EMOTIONS[int(p.argmax())]
            c["confidence"] = round(float(p.max()), 3)
        return {
            "text": text,
            "emotion": top,
            "second": second,
            "probs": dict(zip(EMOTIONS, probs.round(4).tolist())),
            "confidence": round(conf, 4),
            "margin": round(margin, 4),
            "mixed": margin < MIXED_MARGIN,
            # no letters at all (emoji, punctuation, numbers): the model sees no words, any label is a guess
            "no_words": not has_words(text),
            "band": band,
            "band_test_accuracy": self.band_accuracy.get(band),
            "polarity": "negative" if top in NEGATIVE else "positive",
            "clauses": clauses,
            "explanation": self.explain(text, top) if explain else None,
        }


def load_analyzer(models_dir: Path = MODELS_DIR) -> EmotionAnalyzer:
    return EmotionAnalyzer(models_dir)


def analyse_dataframe(
    df: pd.DataFrame, text_col: str, analyzer: EmotionAnalyzer, progress: Callable[[float], None] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Batch analysis -> (one row per review, one row per clause)."""
    texts = df[text_col].fillna("").astype(str).tolist()
    probs = analyzer.predict_proba(texts, progress=(lambda p: progress(0.7 * p)) if progress else None)
    order = np.argsort(probs, axis=1)[:, ::-1]
    conf = probs[np.arange(len(texts)), order[:, 0]]
    margin = conf - probs[np.arange(len(texts)), order[:, 1]]

    reviews = pd.DataFrame({
        "review_id": np.arange(len(texts)),
        "review": texts,
        "emotion": np.array(EMOTIONS)[order[:, 0]],
        "second_emotion": np.array(EMOTIONS)[order[:, 1]],
        "confidence": conf.round(4),
        "confidence_band": [confidence_band(c) for c in conf],
        "mixed_or_uncertain": (margin < MIXED_MARGIN) | ~np.array([has_words(t) for t in texts], dtype=bool),
    })
    reviews["polarity"] = np.where(reviews["emotion"].isin(NEGATIVE), "negative", "positive")
    for j, e in enumerate(EMOTIONS):
        reviews[f"prob_{e}"] = probs[:, j].round(4)

    clause_rows = []
    for rid, t in enumerate(texts):
        for c in analyse_review(t):
            clause_rows.append({"review_id": rid, "clause": c["clause"], "aspect": c["aspect"],
                                "all_aspects": ", ".join(c["all"]), "evidence": c["evidence"]})
    clauses = pd.DataFrame(clause_rows, columns=["review_id", "clause", "aspect", "all_aspects", "evidence"])
    if len(clauses):
        cp = analyzer.predict_proba(clauses["clause"].tolist())
        clauses["emotion"] = np.array(EMOTIONS)[cp.argmax(1)]
        clauses["confidence"] = cp.max(1).round(4)
        # A single-clause review keeps the review-level prediction (identical text, avoids rounding noise)
        single = clauses.groupby("review_id")["clause"].transform("size") == 1
        clauses.loc[single, "emotion"] = reviews.set_index("review_id").loc[clauses.loc[single, "review_id"], "emotion"].values
    else:
        clauses["emotion"], clauses["confidence"] = [], []

    # every aspect any clause mentions (not only each clause's primary one), in order of first mention
    asp = clauses[clauses["aspect"] != NO_ASPECT].groupby("review_id")["all_aspects"].apply(
        lambda s: ", ".join(dict.fromkeys(a.strip() for v in s for a in v.split(",") if a.strip())))
    reviews["aspects"] = reviews["review_id"].map(asp).fillna("")
    if progress:
        progress(1.0)
    return reviews, clauses


def read_review_csv(raw: bytes) -> pd.DataFrame:
    """Read a seller's CSV export: UTF-8 (with or without BOM), else Latin-1; ',', ';', tab or '|' separated.

    The separator is sniffed only among those four characters: pandas' own sniffer (``sep=None``) picks a
    letter as the separator for a one-column file (``review`` -> split on "r").
    """
    import csv
    import io

    if not raw or not raw.strip():
        raise ValueError("the file is empty")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")  # accepts any byte
    lines = text.splitlines()
    header = lines[0] if lines else ""
    if not any(d in header for d in ",;\t|"):
        # One column: reviews may still contain unquoted commas, so split on nothing (\x1f never occurs).
        sep = "\x1f"
    else:
        try:
            sep = csv.Sniffer().sniff("\n".join(lines[:20]), delimiters=",;\t|").delimiter
        except csv.Error:
            sep = next(d for d in ",;\t|" if d in header)
    df = pd.read_csv(io.StringIO(text), sep=sep)
    if df.empty or df.shape[1] == 0:
        raise ValueError("the file has no rows")
    return df


TEXT_COLUMN_GUESSES = ["customer review", "customer_review", "review", "ulasan", "text", "comment", "komentar"]


def guess_text_column(df: pd.DataFrame):
    """The column that most likely holds the review text: a known name, else the column with the longest
    average text (so an export like id, rating, comment still picks 'comment'), else the first column."""
    lower = [str(c).strip().lower() for c in df.columns]
    for g in TEXT_COLUMN_GUESSES:
        if g in lower:
            return df.columns[lower.index(g)]
    obj = [c for c in df.columns if df[c].dtype == object]
    if obj:
        return max(obj, key=lambda c: df[c].fillna("").astype(str).str.len().mean())
    return df.columns[0]


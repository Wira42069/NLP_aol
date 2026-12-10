"""Unit tests for the data pipeline, aspects, insights, evaluation helpers and the deployed analyzer.

    pytest -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aspects import NO_ASPECT, analyse_review, fuzzy_aspects, lexicon_aspects, split_clauses  # noqa: E402
from data_loader import fuzzy_deduplicate, inject_indonesian_typos  # noqa: E402
from eval_utils import (bootstrap_macro_f1, expected_calibration_error, mcnemar_exact,  # noqa: E402
                        paired_bootstrap_delta)
from preprocess import TextNormalizer  # noqa: E402

MODEL = ROOT / "models" / "emotion_model.joblib"


# --------------------------------------------------------------------------- data
def test_fuzzy_deduplication():
    df = pd.DataFrame({"text": [
        "pengiriman sangat cepat dan packing aman",
        "pengiriman sangat cepat dan packing aman sekali ya",  # near-duplicate
        "barang rusak parah tidak bisa dipakai sama sekali",
    ]})
    deduped, dropped = fuzzy_deduplicate(df, threshold=0.5)
    assert len(deduped) == 2 and dropped == 1
    assert "barang rusak" in deduped.iloc[1]["text"]


def test_typo_injection_keeps_word_count():
    original = "kualitas barang sangat bagus dan pengiriman cepat"
    noisy = inject_indonesian_typos(original, noise_level=1.0)
    assert noisy != original
    assert len(noisy.split()) == len(original.split())


def test_split_is_disjoint_and_folds_cover_trainval():
    split = json.loads((ROOT / "data" / "processed" / "split.json").read_text(encoding="utf-8"))
    test = set(split["test"])
    trval = set(split["train"]) | set(split["val"])
    assert not (test & trval), "test reviews leak into train/val"
    for fold in split["cv_folds"]:
        assert not (set(fold["train"]) & set(fold["val"]))
        assert set(fold["train"]) | set(fold["val"]) == trval
    all_val = [i for f in split["cv_folds"] for i in f["val"]]
    assert len(all_val) == len(set(all_val)) == len(trval), "every train+val review is validated exactly once"


def test_text_normalizer_presets():
    raw = "Barangnya BAGUSSSS bgt!!! gak nyesel https://tokopedia.com/x"
    assert TextNormalizer("raw").transform([raw])[0] == raw
    cleaned = TextNormalizer("cleaned").transform([raw])[0]
    assert "https" not in cleaned and "!!!" not in cleaned and "bagus" in cleaned
    slang = TextNormalizer("cleaned_slang").transform([raw])[0]
    assert "banget" in slang and "tidak" in slang  # bgt -> banget, gak -> tidak


# --------------------------------------------------------------------------- aspects
def test_split_clauses_on_contrast_words():
    clauses = split_clauses("Pengiriman cepat tapi barangnya rusak. Seller ramah")
    assert clauses == ["Pengiriman cepat", "tapi barangnya rusak", "Seller ramah"]


def test_lexicon_matches_suffixes_and_fuzzy_matches_typos():
    assert "Shipping/Delivery" in lexicon_aspects("pengirimannya lama")
    assert "Packaging" in lexicon_aspects("packingnya rapi")
    assert "Shipping/Delivery" in fuzzy_aspects("pengirman lambat")   # typo
    assert "Pricing" in fuzzy_aspects("hrga oke")                     # dropped vowel
    assert fuzzy_aspects("mantap") == {}                              # no false fuzzy hit


def test_analyse_review_gives_one_aspect_per_clause():
    out = analyse_review("Pengiriman cepat, tapi kualitas jelek.")
    assert [c["aspect"] for c in out] == ["Shipping/Delivery", "Product Quality"]
    assert analyse_review("mantap")[0]["aspect"] == NO_ASPECT


@pytest.mark.parametrize("clause,expected", [
    ("Jahitan rapi", {"Product Quality"}),             # adjective attaches to the noun before it
    ("packing rapi", {"Packaging"}),
    ("respon cepat", {"Seller Service"}),
    ("Pengiriman cepat", {"Shipping/Delivery"}),
    ("fast delivery", {"Shipping/Delivery"}),           # English order: adjective before the noun
    ("cepat rusak", {"Product Quality"}),               # adverbial speed word before a failure verb
    ("bagus murah", {"Product Quality", "Pricing"}),   # no noun to attach to: keeps its own aspect
    ("barang sesuai deskripsi", {"Product Quality"}),
    ("barang sdh diterima dan rasanya enak", {"Product Quality"}),  # receipt verb defers to a real aspect
    ("barang sdh diterima", {"Shipping/Delivery"}),     # ...but counts when it is all the clause says
    ("sesuai pesanan dan cepat sampai", {"Product Quality", "Shipping/Delivery"}),  # "dan" separates conjuncts
])
def test_context_dependent_aspect_words(clause, expected):
    assert {a for c in analyse_review(clause) for a in c["all"]} == expected


# --------------------------------------------------------------------------- insights
def test_clauses_with_two_aspects_count_for_both():
    from insights import aspect_emotion_matrix, aspect_summary, evidence

    clauses = pd.DataFrame([
        {"review_id": 0, "clause": "packing rapi harga murah", "aspect": "Packaging",
         "all_aspects": "Packaging, Pricing", "emotion": "happy", "confidence": 0.9},
        {"review_id": 1, "clause": "harga mahal", "aspect": "Pricing", "all_aspects": "Pricing",
         "emotion": "anger", "confidence": 0.8},
    ])
    mat = aspect_emotion_matrix(clauses)
    assert mat.loc["Pricing", "happy"] == 1 and mat.loc["Packaging", "happy"] == 1
    summ = aspect_summary(clauses, min_mentions=1).set_index("aspect")
    assert summ.loc["Pricing", "reviews_mentioning"] == 2
    assert evidence(clauses, "Pricing") == ["harga mahal"]



def test_priorities_rank_the_most_negative_aspect_first():
    from insights import priorities

    rows = []
    for rid in range(6):
        rows.append({"review_id": rid, "clause": "kurir lama", "aspect": "Shipping/Delivery",
                     "emotion": "anger", "confidence": 0.9})
        rows.append({"review_id": rid, "clause": "harga murah", "aspect": "Pricing",
                     "emotion": "happy" if rid else "sadness", "confidence": 0.8})
    pr = priorities(pd.DataFrame(rows))
    assert pr[0]["aspect"] == "Shipping/Delivery"
    assert "100%" in pr[0]["text"] and pr[0]["evidence"]


# --------------------------------------------------------------------------- evaluation helpers
def test_ece_is_zero_when_confidence_matches_accuracy():
    conf = np.array([0.8] * 10)
    correct = np.array([1] * 8 + [0] * 2)
    assert expected_calibration_error(conf, correct) == pytest.approx(0.0)
    assert expected_calibration_error(np.ones(4), np.zeros(4)) == pytest.approx(1.0)


def test_bootstrap_and_significance_helpers():
    rng = np.random.default_rng(0)
    y = rng.choice(["a", "b", "c"], 200)
    good = np.where(rng.random(200) < 0.8, y, "a")
    bad = np.where(rng.random(200) < 0.4, y, "a")
    lo, hi = bootstrap_macro_f1(y, good, n_boot=300)
    assert lo < hi
    d = paired_bootstrap_delta(y, good, bad, n_boot=300)
    assert d["delta"] > 0 and d["ci_low"] > 0 and d["p_not_better"] < 0.05
    assert mcnemar_exact(y, good, good)["p_value"] == 1.0
    assert mcnemar_exact(y, good, bad)["p_value"] < 0.05


def test_behavioural_test_file_is_well_formed():
    bt = pd.read_csv(ROOT / "data" / "behavioral_tests.csv")
    assert set(bt["test_type"]) <= {"MFT", "INV", "DIR"}
    pairs = bt[bt["test_type"] != "MFT"]
    assert pairs["text_b"].notna().all()
    assert set(bt["expectation"]) <= {"anger", "fear", "happy", "love", "sadness", "positive", "negative",
                                      "same_emotion", "same_polarity", "positive_to_negative"}


# --------------------------------------------------------------------------- deployed analyzer
@pytest.fixture(scope="module")
def analyzer():
    if not MODEL.exists():
        pytest.skip("Run `python src/train_final.py` to create models/emotion_model.joblib")
    from inference import load_analyzer

    return load_analyzer()


def test_probabilities_are_a_distribution(analyzer):
    p = analyzer.predict_proba(["pengiriman cepat sekali", "barang rusak kecewa", ""])
    assert p.shape == (3, 5)
    assert np.allclose(p.sum(1), 1.0, atol=1e-6)


def test_analyse_returns_consistent_fields(analyzer):
    res = analyzer.analyse("Pengiriman cepat, tapi barangnya rusak dan seller tidak respon.")
    assert res["emotion"] in analyzer.labels and 0 <= res["confidence"] <= 1
    assert res["emotion"] == max(res["probs"], key=res["probs"].get)
    assert len(res["clauses"]) == 2 and all("emotion" in c for c in res["clauses"])
    assert res["band"] in {"low", "medium", "high"}


def test_explanation_is_faithful_for_linear_models(analyzer):
    """Token scores must add up exactly to the linear class score (relative to the class mean)."""
    clf = analyzer.pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        pytest.skip("exactness only holds for a single linear model")
    text = "Barangnya bagus banget tapi pengiriman lama, kecewa."
    exp = analyzer.explain(text, "sadness")
    norm, feats, W, _, _ = analyzer._linear
    seen = norm.transform([text])[0] if norm is not None else text
    x = feats.transform([seen])
    k = analyzer.labels.index("sadness")
    expected = float(np.asarray(x @ W[k]).ravel()[0])
    assert sum(s for _, s in exp["tokens"]) == pytest.approx(expected, abs=1e-3)
    # ...and these (class-centred) weights reproduce the deployed model's probabilities, temperature included,
    # so the highlighted words explain the very numbers the seller sees.
    if hasattr(clf, "intercept_"):
        logits = np.asarray(x @ W.T).ravel() + np.asarray(clf.intercept_)[analyzer._order]
        p = np.exp(logits - logits.max())
        assert np.allclose(p / p.sum(), analyzer.predict_proba([text])[0], atol=1e-6)


def test_word_bigram_is_credited_only_to_its_adjacent_words():
    """A bigram feature such as "kurir lama" must not leak credit to a distant "lama"."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline

    from inference import EMOTIONS, EmotionAnalyzer

    texts = ["kurir lama barang lama", "kurir cepat", "barang bagus", "lama sekali", "barang rusak kurir"]
    feats = FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2)))])
    pipe = Pipeline([("features", feats), ("clf", LogisticRegression())]).fit(texts, EMOTIONS)
    an = EmotionAnalyzer.__new__(EmotionAnalyzer)
    an.pipe, an._order = pipe, list(range(5))
    names = feats.get_feature_names_out()
    names = np.array([n.split("__", 1)[-1] for n in names])
    W = np.zeros((5, len(names)))
    W[0, list(names).index("kurir lama")] = 1.0                # only this feature carries weight
    an.__dict__["_linear"] = (None, feats, W, names, np.zeros(len(names), bool))
    scores = dict(enumerate(s for _, s in an.explain("kurir lama barang lama", "anger")["tokens"]))
    x = feats.transform(["kurir lama barang lama"]).toarray()[0][list(names).index("kurir lama")]
    assert scores[0] == pytest.approx(x / 2, abs=1e-4) and scores[1] == pytest.approx(x / 2, abs=1e-4)
    assert scores[2] == 0 and scores[3] == 0                   # the second "lama" is not part of the bigram


def test_temperature_scaling_recovers_t_and_keeps_predictions():
    from sklearn.linear_model import LogisticRegression

    from calibration import TemperatureScaledClassifier, fit_temperature

    rng = np.random.default_rng(0)
    logits = rng.normal(size=(4000, 5)) * 3
    p = np.exp(logits / 2.0)
    p /= p.sum(1, keepdims=True)                      # labels drawn with a true temperature of 2
    y = np.array([rng.choice(5, p=row) for row in p])
    assert fit_temperature(logits, y) == pytest.approx(2.0, rel=0.1)

    X = rng.normal(size=(300, 10))
    yy = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 1)
    m = TemperatureScaledClassifier(LogisticRegression(C=0.1), cv=3).fit(X, yy)
    assert (m.predict(X) == m.estimator_.predict(X)).all()      # arg-max unchanged
    assert np.allclose(m.predict_proba(X).sum(1), 1.0)
    assert np.allclose(m.predict_proba(X), m.predict_proba_uncalibrated(X)) == (abs(m.temperature_ - 1) < 1e-6)


@pytest.mark.parametrize("raw, columns, n_rows", [
    (b"review\nbagus, murah\nrusak; kecewa\n", ["review"], 2),             # one column, unquoted commas
    (b"\xef\xbb\xbfreview\nMantap\nKecewa\n", ["review"], 2),               # Excel BOM
    ("id;ulasan\n1;Sesuai, cepat\n2;Kecewa\n".encode("latin-1"), ["id", "ulasan"], 2),
    (b'Customer Review,rating\n"Bagus, cepat",5\nJelek,1\n', ["Customer Review", "rating"], 2),
    (b'review\n"Barang bagus.\nKurir lama."\nOke\n', ["review"], 2),         # quoted line break
])
def test_review_csv_reader_handles_real_exports(raw, columns, n_rows):
    from inference import read_review_csv
    df = read_review_csv(raw)
    assert list(df.columns) == columns and len(df) == n_rows


@pytest.mark.parametrize("raw", [b"", b"review\n"])
def test_review_csv_reader_rejects_empty_files(raw):
    from inference import read_review_csv
    with pytest.raises(ValueError):
        read_review_csv(raw)


def test_text_column_guess_prefers_known_names_then_longest_text():
    from inference import guess_text_column
    assert guess_text_column(pd.DataFrame({"id": [1], "Ulasan": ["x"]})) == "Ulasan"
    df = pd.DataFrame({"id": ["a1"], "rating": ["5"], "komentar_pembeli": ["barang bagus sekali"]})
    assert guess_text_column(df) == "komentar_pembeli"


def test_reviews_without_letters_are_flagged():
    from inference import has_words
    assert not has_words("!!!???") and not has_words("😍👍") and not has_words("12345")
    assert has_words("ok") and has_words("bagus!!!")


def test_label_helper_validates_answers_and_matches_the_scorers():
    import label_helper as lh
    from aspects import ASPECTS
    from data_loader import EMOTIONS
    from evaluate import ERROR_CATEGORIES
    assert lh.ASPECTS == ASPECTS and lh.EMOTIONS == list(EMOTIONS) and lh.ERROR_CATEGORIES == ERROR_CATEGORIES
    assert lh.parse_answer("2 1 2", lh.ASPECTS, multi=True) == "Product Quality;Shipping/Delivery"
    assert lh.parse_answer("0", lh.ASPECTS, multi=True, allow_none=True) == "No aspect detected"
    assert lh.parse_answer(" 3 ", lh.EMOTIONS) == "happy"
    for bad in ["", "6", "1 2", "x"]:
        with pytest.raises(ValueError):
            lh.parse_answer(bad, lh.EMOTIONS)
    with pytest.raises(lh.Skip):
        lh.parse_answer("s", lh.EMOTIONS)
    with pytest.raises(lh.Quit):
        lh.parse_answer("q", lh.EMOTIONS)

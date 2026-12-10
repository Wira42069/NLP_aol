"""Aspect-level analysis: clause segmentation + lexicon and fuzzy (edit-distance) aspect tagging.

Why clauses? Real reviews mix aspects and emotions in one sentence:

    "Pengiriman cepat, tapi barangnya rusak dan seller tidak respon."
     -> [Shipping/Delivery: happy]  [Product Quality: anger]  [Seller Service: anger]

Labelling the whole review with one emotion would hide exactly the information a seller needs, so the
review is split into clauses at sentence punctuation, commas and Indonesian contrast connectives
("tapi", "namun", "sayangnya", "padahal", ...). Each clause gets

1. an aspect from a hand-written **lexicon** (high precision, transparent), matching common Indonesian
   suffixes too ("pengirimannya", "packingnya", "kurirnya"). Context-dependent words are disambiguated
   by word order: a generic adjective ("cepat", "rapi", "bagus") attaches to the aspect noun before it
   ("respon cepat" -> Seller Service, "jahitan rapi" -> Product Quality), "cepat rusak" is about the
   product, and receipt verbs ("barang datang") only count when nothing else names an aspect;
2. if nothing matches exactly, a **fuzzy lexicon** match: tokens of 4+ characters are compared with
   lexicon words by normalised edit similarity (``difflib``), catching typos such as "pengirman",
   "kurrir", "pakingnya", "kwalitas";
3. (optional, OFF by default) a **FastText** fallback: every token is embedded with subword n-grams and
   the clause takes the aspect whose seed centroid is most similar to one of its tokens. ``--evaluate``
   showed that a FastText model trained on only ~4.7k reviews captures spelling, not meaning
   ("atas" -> Product Quality, "mantap" -> Seller Service), so it is kept only as a rejected alternative;
4. an emotion from the review-level classifier applied to the clause text (done in ``inference.py``).

The layers are evaluated separately in ``--evaluate`` (coverage, and consistency under injected typos).

    python src/aspects.py --train      # train the small FastText model (models/aspect_fasttext.model)
    python src/aspects.py --evaluate   # coverage stats + scores against data/aspect_gold.csv if labelled
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FASTTEXT_PATH = MODELS_DIR / "aspect_fasttext.model"
GOLD_PATH = ROOT / "data" / "aspect_gold.csv"

ASPECTS = ["Shipping/Delivery", "Product Quality", "Packaging", "Pricing", "Seller Service"]
NO_ASPECT = "No aspect detected"

LEXICON: dict[str, list[str]] = {
    "Shipping/Delivery": ["pengiriman", "kirim", "dikirim", "terkirim", "kurir", "ekspedisi", "ongkir", "paket",
                          "lambat", "telat", "cepat", "kilat", "jne", "jnt", "j&t", "sicepat", "anteraja",
                          "gosend", "grab", "resi", "estimasi", "nyampe", "sampe", "datang", "diterima",
                          "delivery", "shipping"],
    "Product Quality": ["kualitas", "bahan", "rusak", "awet", "cacat", "mulus", "original", "ori", "palsu",
                        "kw", "jelek", "bagus", "berfungsi", "fungsi", "jahitan", "tipis", "tebal", "kasar",
                        "lembut", "nyaman", "sesuai", "ukuran", "warna", "mati", "pecah", "retak", "error",
                        "baterai", "suara", "rasa", "enak", "wangi", "kualitasnya", "quality"],
    "Packaging": ["packing", "packaging", "bungkus", "dibungkus", "kemasan", "dikemas", "bubble", "wrap",
                  "kardus", "dus", "box", "lakban", "penyok", "bocor", "rapi", "rapih", "segel"],
    "Pricing": ["harga", "murah", "mahal", "terjangkau", "promo", "diskon", "worth", "sepadan", "ongkos",
                "biaya", "hemat", "cashback", "budget", "price"],
    "Seller Service": ["seller", "penjual", "admin", "toko", "respon", "respons", "fast", "slow", "ramah",
                       "pelayanan", "layanan", "balas", "dibalas", "balasan", "chat", "cs", "retur", "refund",
                       "komplain", "tanggung", "amanah", "jujur", "ditanya", "tanggap", "response", "service"],
}
# Disambiguation of context-dependent lexicon words (see tag_clause):
# * Generic adjectives describe the noun they follow - Indonesian puts the adjective after the noun:
#   "respon CEPAT" is seller service, "jahitan RAPI" product quality, "packing BAGUS" packaging. Such a word
#   is attached to an aspect noun among the 3 preceding content words (fillers such as "nya", "sangat",
#   "yg" are skipped); with no noun there ("bagus murah", "pengantaran cepat") it keeps its own aspect.
# * Receipt verbs ("barang DATANG", "sudah DITERIMA") say the parcel arrived, not how the shipping was: they
#   count as Shipping only when the clause has no other aspect word.
GENERIC_ADJECTIVES = {"cepat", "lambat", "fast", "slow", "rapi", "rapih", "bagus", "jelek"}
RECEIPT_WORDS = {"datang", "diterima"}
# English puts the adjective first: "fast delivery", "slow response" -> attach to the next content word.
FORWARD_ADJECTIVES = {"fast", "slow"}
# Indonesian speed words used as adverbs before a failure verb describe the product, not the shipping:
# "cepat rusak" (breaks quickly), "cepat habis" (runs out quickly).
ADVERBIAL_SPEED = {"cepat", "lambat"}
FAILURE_VERBS = {"rusak", "habis", "mati", "pecah", "retak", "luntur", "sobek", "robek", "lepas", "copot",
                 "panas", "error", "bocor", "pudar", "kusam"}
FILLERS = {"nya", "yg", "yang", "sangat", "sgt", "banget", "bgt", "sekali", "makin", "semakin", "juga", "jg",
           "sih", "cukup", "lumayan", "agak", "kurang", "tidak", "tdk", "gak", "ga", "nggak", "tak", "sudah",
           "sdh", "udah", "aja", "saja", "lebih", "paling", "terlalu", "super", "pun", "ini", "itu", "is",
           "very", "so"}
ATTACH_WINDOW = 3
# "dan" / "&" / "tapi" separate conjuncts ("sesuai pesanan DAN cepat sampai": cepat is not about pesanan),
# except between coordinated adjectives ("packaging aman DAN bagus"): the scan only crosses them when the
# word right before is itself evaluative.
CONJUNCTIONS = {"dan", "&", "n", "and", "tapi", "tp", "serta", "plus"}
EVALUATIVE = GENERIC_ADJECTIVES | {"aman", "baik", "oke", "ok", "mantap", "mantab", "bersih", "kuat", "halus",
                                   "lembut", "tebal", "tipis", "murah", "mahal", "ramah", "sesuai", "mulus"}
# Seed words for the FastText fallback (a subset of the lexicon, deliberately unambiguous)
FASTTEXT_SEEDS: dict[str, list[str]] = {
    "Shipping/Delivery": ["pengiriman", "kurir", "ekspedisi", "kirim", "paket", "ongkir"],
    "Product Quality": ["kualitas", "bahan", "rusak", "cacat", "awet", "original"],
    "Packaging": ["packing", "kemasan", "bubble", "kardus", "bungkus", "lakban"],
    "Pricing": ["harga", "murah", "mahal", "diskon", "promo", "terjangkau"],
    "Seller Service": ["seller", "penjual", "admin", "respon", "pelayanan", "ramah"],
}
FASTTEXT_THRESHOLD = 0.55
FUZZY_THRESHOLD = 0.8

_CONTRAST = r"tapi|tetapi|namun|sayangnya|sayang|padahal|sedangkan|walaupun|walau|meskipun|meski|cuma|cuman|hanya saja|tp"
_SPLIT_RE = re.compile(rf"[.!?;\n]+|,|\s(?=(?:{_CONTRAST})\b)", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9&]+")
_SUFFIX = r"(?:nya|an|in|kan)?"


# --------------------------------------------------------------------------- #
# Segmentation and lexicon
# --------------------------------------------------------------------------- #
def split_clauses(text: str, min_tokens: int = 2) -> list[str]:
    """Split a review into clauses; very short fragments are merged into the previous clause."""
    parts = [p.strip(" ,-") for p in _SPLIT_RE.split(str(text)) if p and p.strip(" ,-")]
    clauses: list[str] = []
    for p in parts:
        if clauses and len(p.split()) < min_tokens:
            clauses[-1] = f"{clauses[-1]} {p}"
        else:
            clauses.append(p)
    return clauses or [str(text).strip()]


@lru_cache(maxsize=1)
def _lexicon_patterns() -> dict[str, re.Pattern]:
    pats = {}
    for aspect, words in LEXICON.items():
        alt = "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True))
        pats[aspect] = re.compile(rf"(?<![a-z0-9])(?:{alt}){_SUFFIX}(?![a-z0-9])")
    return pats


def lexicon_aspects(text: str) -> dict[str, list[str]]:
    """{aspect: [matched words]} for every aspect whose lexicon matches the text."""
    t = str(text).lower()
    hits = {}
    for aspect, pat in _lexicon_patterns().items():
        found = [m.group(0) for m in pat.finditer(t)]
        if found:
            hits[aspect] = found
    return hits


@lru_cache(maxsize=1)
def _fuzzy_index() -> dict[str, list[tuple[str, str]]]:
    """first letter -> [(lexicon word, aspect)] for words long enough to fuzzy-match safely."""
    idx: dict[str, list[tuple[str, str]]] = {}
    for aspect, words in LEXICON.items():
        for w in words:
            if len(w) >= 4 and w.isalpha():
                idx.setdefault(w[0], []).append((w, aspect))
    return idx


@lru_cache(maxsize=20_000)
def _fuzzy_token(tok: str) -> tuple[str, str, float] | None:
    from difflib import SequenceMatcher

    base = re.sub(r"(nya|in|kan)$", "", tok) if len(tok) > 6 else tok
    best = None
    for w, aspect in _fuzzy_index().get(base[:1], []):
        if abs(len(w) - len(base)) > 2:
            continue
        r = SequenceMatcher(None, base, w).ratio()
        need = FUZZY_THRESHOLD if len(base) >= 6 else 0.85  # short words need a closer match
        if r >= need and r < 1.0 and (best is None or r > best[2]):
            best = (aspect, w, r)
    return best


def fuzzy_aspects(text: str) -> dict[str, list[str]]:
    """{aspect: ["typo->word"]} using edit similarity against the lexicon."""
    hits: dict[str, list[str]] = {}
    for tok in tokenize(text):
        if len(tok) < 4:
            continue
        m = _fuzzy_token(tok)
        if m:
            hits.setdefault(m[0], []).append(f"{tok}~{m[1]}")
    return hits


# --------------------------------------------------------------------------- #
# FastText fallback
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def train_fasttext(texts: list[str]):
    """Small subword model; bucket=50k keeps the file ~20 MB so it can ship with the app."""
    from gensim.models import FastText

    return FastText(sentences=[tokenize(t) for t in texts], vector_size=100, window=5, min_count=2,
                    min_n=3, max_n=5, bucket=50_000, epochs=15, workers=4, seed=42)


class FastTextAspects:
    def __init__(self, path: Path = FASTTEXT_PATH, threshold: float = FASTTEXT_THRESHOLD):
        from gensim.models import FastText

        self.wv = FastText.load(str(path)).wv
        self.threshold = threshold
        self.centroids = {}
        for aspect, seeds in FASTTEXT_SEEDS.items():
            v = np.mean([self.wv[w] for w in seeds], axis=0)
            self.centroids[aspect] = v / np.linalg.norm(v)

    def scores(self, text: str) -> dict[str, float]:
        toks = [t for t in tokenize(text) if len(t) >= 3]
        if not toks:
            return {}
        M = np.vstack([self.wv[t] for t in toks])
        M = M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-9, None)
        return {a: float((M @ c).max()) for a, c in self.centroids.items()}

    def best(self, text: str) -> tuple[str, float, str]:
        """(aspect, similarity, triggering token) or (NO_ASPECT, best_sim, "")."""
        toks = [t for t in tokenize(text) if len(t) >= 3]
        if not toks:
            return NO_ASPECT, 0.0, ""
        M = np.vstack([self.wv[t] for t in toks])
        M = M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-9, None)
        best = (NO_ASPECT, 0.0, "")
        for a, c in self.centroids.items():
            sims = M @ c
            j = int(sims.argmax())
            if sims[j] > best[1]:
                best = (a, float(sims[j]), toks[j])
        return best if best[1] >= self.threshold else (NO_ASPECT, best[1], "")


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=2)
def _word_class_re(kind: str) -> re.Pattern:
    words = GENERIC_ADJECTIVES if kind == "adj" else RECEIPT_WORDS
    alt = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?:{alt}){_SUFFIX}")


def _word_class(hit: str) -> str:
    """'adj', 'receipt' or 'anchor' for a lexicon hit ("rapinya") or fuzzy hit ("cepet~cepat")."""
    base = hit.split("~")[-1]
    for kind in ("adj", "receipt"):
        if _word_class_re(kind).fullmatch(base):
            return kind
    return "anchor"


def _disambiguate(clause: str, hits: dict[str, list[str]]) -> dict[str, list[str]]:
    """Re-assign context-dependent hits (see GENERIC_ADJECTIVES, RECEIPT_WORDS, ADVERBIAL_SPEED):
    a generic adjective attached to an aspect noun defers to it; an adverbial speed word before a failure
    verb counts for Product Quality; a receipt verb counts only when nothing else names an aspect."""
    toks = tokenize(clause)
    surface_class = {w.split("~")[0]: _word_class(w) for ws in hits.values() for w in ws}
    anchor_pos = {i for i, t in enumerate(toks) if surface_class.get(t) == "anchor"}

    def content(j: int) -> bool:
        return toks[j] not in FILLERS and surface_class.get(toks[j]) != "adj"

    def next_content(i: int) -> int:
        j = i + 1
        while j < len(toks) and not content(j):
            j += 1
        return j

    def attached_back(i: int) -> bool:  # an aspect noun among the preceding content words: "respon cepat"
        seen, j = 0, i - 1
        while j >= 0 and seen < ATTACH_WINDOW:
            if j in anchor_pos:
                return True
            if toks[j] in CONJUNCTIONS and not (j > 0 and toks[j - 1] in EVALUATIVE):
                return False
            seen += content(j)
            j -= 1
        return False

    adverbial: list[str] = []  # "cepat rusak": the speed word becomes evidence for Product Quality

    def resolve(surface: str, base: str) -> str:
        """'keep', 'drop' or 'quality' for a generic adjective (all occurrences must agree to drop)."""
        occ = [i for i, t in enumerate(toks) if t == surface]
        verdicts = []
        for i in occ:
            nxt = next_content(i)
            if base in ADVERBIAL_SPEED and nxt < len(toks) and re.sub(r"nya$", "", toks[nxt]) in FAILURE_VERBS:
                verdicts.append("quality")
            elif attached_back(i) or (base in FORWARD_ADJECTIVES and nxt in anchor_pos):
                verdicts.append("drop")
            else:
                verdicts.append("keep")
        if not verdicts or "keep" in verdicts:
            return "keep"
        return "quality" if "quality" in verdicts else "drop"

    out: dict[str, list[str]] = {}
    for aspect, ws in hits.items():
        keep = []
        for w in ws:
            kind, surface, base = _word_class(w), w.split("~")[0], w.split("~")[-1]
            base = next((g for g in GENERIC_ADJECTIVES if re.fullmatch(rf"{g}{_SUFFIX}", base)), base)
            if kind == "receipt" and anchor_pos:
                continue
            if kind == "adj":
                verdict = resolve(surface, base)
                if verdict == "quality":
                    adverbial.append(w)
                    continue
                if verdict == "drop":
                    continue
            keep.append(w)
        if keep:
            out[aspect] = keep
    if adverbial:
        out.setdefault("Product Quality", []).extend(adverbial)
    return out


def tag_clause(clause: str, ft: FastTextAspects | None = None, fuzzy: bool = True,
               disambiguate: bool = True) -> dict:
    """Aspect(s) of one clause. Primary = most lexicon hits (ties -> first mentioned)."""
    hits = lexicon_aspects(clause)
    source = "lexicon" if hits else ""
    if fuzzy:
        fz = fuzzy_aspects(clause)
        for a, ws in fz.items():
            hits.setdefault(a, []).extend(ws)
        if fz:
            source = "lexicon+fuzzy" if source else "fuzzy"
    if hits and disambiguate:
        hits = _disambiguate(clause, hits)
    if hits:
        low = clause.lower()
        primary = sorted(hits, key=lambda a: (-len(hits[a]), low.find(hits[a][0].split("~")[0])))[0]
        return {"aspect": primary, "all": list(hits), "source": source,
                "evidence": ", ".join(sorted({w for v in hits.values() for w in v}))}
    if ft is not None:
        aspect, sim, tok = ft.best(clause)
        if aspect != NO_ASPECT:
            return {"aspect": aspect, "all": [aspect], "source": f"fasttext ({sim:.2f})", "evidence": tok}
    return {"aspect": NO_ASPECT, "all": [], "source": "-", "evidence": ""}


def analyse_review(text: str, ft: FastTextAspects | None = None, fuzzy: bool = True) -> list[dict]:
    """One dict per clause: clause text, aspect, all aspects, source, evidence."""
    return [{"clause": c, **tag_clause(c, ft, fuzzy)} for c in split_clauses(text)]


def review_aspects(text: str, ft: FastTextAspects | None = None, fuzzy: bool = True) -> list[str]:
    return sorted({a for c in analyse_review(text, ft, fuzzy) for a in c["all"]})


# --------------------------------------------------------------------------- #
# CLI: train / evaluate
# --------------------------------------------------------------------------- #
def _cmd_train() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from data_loader import load_dataset_and_split

    df, split, _ = load_dataset_and_split()
    trval = df[df["id"].isin(set(split["train"]) | set(split["val"]))]
    model = train_fasttext(trval["text"].tolist())
    model.save(str(FASTTEXT_PATH))
    size = sum(p.stat().st_size for p in MODELS_DIR.glob("aspect_fasttext.model*")) / 1e6
    print(f"Saved {FASTTEXT_PATH.name} ({size:.1f} MB, vocab {len(model.wv.key_to_index)})")
    for probe in ["pengirman", "pakingnya", "kurirnya", "hrga", "selernya", "kwalitas"]:
        sims = FastTextAspects().scores(probe)
        best = max(sims, key=sims.get)
        print(f"  typo probe {probe!r:14s} -> {best} ({sims[best]:.2f})")


def _cmd_evaluate() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from data_loader import load_dataset_and_split

    df, split, _ = load_dataset_and_split()
    test = df[df["id"].isin(split["test"])].reset_index(drop=True)
    ft = FastTextAspects() if FASTTEXT_PATH.exists() else None

    rows = []
    for _, r in test.iterrows():
        for c in analyse_review(r["text"]):  # deployed tagger: lexicon + fuzzy
            rows.append({"id": r["id"], **c})
    cl = pd.DataFrame(rows)

    if ft is not None:  # evidence for rejecting the FastText fallback: what would it add?
        fb = []
        for _, r in test.iterrows():
            for c in analyse_review(r["text"], ft):
                if c["source"].startswith("fasttext"):
                    fb.append({"id": r["id"], "clause": c["clause"], "fasttext_aspect": c["aspect"],
                               "trigger_token": c["evidence"], "cosine": float(c["source"][10:-1]),
                               "human_judgement_correct(y/n)": ""})
        fb = pd.DataFrame(fb).sort_values("cosine", ascending=False)
        fb.iloc[:: max(1, len(fb) // 30)].to_csv(RESULTS_DIR / "aspect_fasttext_fallback_sample.csv", index=False)
    stats = {
        "test_reviews": int(len(test)),
        "clauses": int(len(cl)),
        "clauses_per_review_mean": round(len(cl) / len(test), 2),
        "reviews_with_multiple_aspects": int(cl[cl["aspect"] != NO_ASPECT].groupby("id")["aspect"].nunique().gt(1).sum()),
        "tagger": "lexicon + fuzzy (deployed)",
        "clause_no_aspect": round(float(cl["aspect"].eq(NO_ASPECT).mean()), 4),
        "review_coverage_any_aspect": round(float(cl.groupby("id")["aspect"].apply(lambda s: (s != NO_ASPECT).any()).mean()), 4),
        "aspect_distribution_clauses": cl["aspect"].value_counts().to_dict(),
        "source_distribution_clauses": cl["source"].str.replace(r" \(.*\)", "", regex=True).value_counts().to_dict(),
    }

    # Label-free robustness: does each tagger find the same aspects after typos are injected?
    # Reference = the tagger's own output on the clean text; we report the share of those aspects that
    # are still found on `text_noisy` (aspect recall under noise) and the mean Jaccard overlap.
    systems = {
        "lexicon": dict(ft=None, fuzzy=False),
        "lexicon+fuzzy": dict(ft=None, fuzzy=True),
        "lexicon+fasttext": dict(ft=ft, fuzzy=False),
        "lexicon+fuzzy+fasttext": dict(ft=ft, fuzzy=True),
    }
    noisy_rows = test[test["text"] != test["text_noisy"]]
    robust = {}
    for name, kw in systems.items():
        kept = total = 0
        jac = []
        extra = 0
        for _, r in noisy_rows.iterrows():
            a = set(review_aspects(r["text"], **kw))
            b = set(review_aspects(r["text_noisy"], **kw))
            kept += len(a & b); total += len(a); extra += len(b - a)
            if a or b:
                jac.append(len(a & b) / len(a | b))
        robust[name] = {"aspect_recall_under_typos": round(kept / max(total, 1), 4),
                        "mean_jaccard": round(float(np.mean(jac)) if jac else 1.0, 4),
                        "new_aspects_after_typos": int(extra),
                        "coverage_clean_reviews": round(float(np.mean([bool(review_aspects(t, **kw)) for t in test["text"]])), 4)}
    stats["typo_robustness"] = {"n_reviews_with_injected_typos": int(len(noisy_rows)), **robust}

    # What does generic-word disambiguation change? Every changed clause is written out for a human check.
    changes = []
    for _, r in test.iterrows():
        for c in split_clauses(r["text"]):
            old, new = tag_clause(c, disambiguate=False), tag_clause(c)
            if set(old["all"]) != set(new["all"]):
                changes.append({"id": r["id"], "clause": c, "aspects_without_disambiguation": "; ".join(old["all"]),
                                "aspects_with_disambiguation": "; ".join(new["all"]), "evidence": old["evidence"],
                                "human_judgement (better/worse/same)": ""})
    pd.DataFrame(changes).to_csv(RESULTS_DIR / "aspect_disambiguation_changes.csv", index=False)
    stats["disambiguation"] = {"generic_adjectives": sorted(GENERIC_ADJECTIVES), "receipt_words": sorted(RECEIPT_WORDS),
                               "adverbial_speed_words": sorted(ADVERBIAL_SPEED),
                               "attach_window": ATTACH_WINDOW, "clauses_changed": len(changes),
                               "clauses_total": int(len(cl))}

    # Gold-label evaluation (review level, multi-label) if the team has annotated the sample
    if GOLD_PATH.exists():
        gold = pd.read_csv(GOLD_PATH)
        gold = gold[gold["gold_aspects"].notna() & (gold["gold_aspects"].astype(str).str.strip() != "")]
        if len(gold):
            from sklearn.metrics import classification_report
            from sklearn.preprocessing import MultiLabelBinarizer

            def parse(s):
                return [a.strip() for a in str(s).split(";") if a.strip() and a.strip() != NO_ASPECT]

            y_true = [parse(s) for s in gold["gold_aspects"]]
            # each entry measures exactly what its name says (fuzzy matching is ON by default in analyse_review)
            systems = {
                "lexicon_only": lambda t: review_aspects(t, None, fuzzy=False),
                "lexicon+fuzzy (deployed)": lambda t: review_aspects(t, None, fuzzy=True),
            }
            if ft is not None:
                systems["lexicon+fasttext"] = lambda t: review_aspects(t, ft, fuzzy=False)
                systems["lexicon+fuzzy+fasttext"] = lambda t: review_aspects(t, ft, fuzzy=True)
            mlb = MultiLabelBinarizer(classes=ASPECTS)
            stats["gold_n"] = int(len(gold))
            for name, fn in systems.items():
                y_pred = [fn(t) for t in gold["text"]]
                rep = classification_report(mlb.fit_transform(y_true), mlb.transform(y_pred), target_names=ASPECTS,
                                            output_dict=True, zero_division=0)
                stats[f"gold_{name}"] = {k: {m: round(v, 4) for m, v in d.items()} for k, d in rep.items()}
            print(f"Scored against {len(gold)} human-labelled reviews in {GOLD_PATH.name}")
    else:
        sample = test.sample(n=min(100, len(test)), random_state=7)[["id", "text"]]
        sample["gold_aspects"] = ""
        sample["annotator"] = ""
        sample.to_csv(GOLD_PATH, index=False)
        print(f"Wrote an annotation template to {GOLD_PATH} - fill `gold_aspects` "
              f"(';'-separated, from {ASPECTS}) by hand, then re-run --evaluate.")

    (RESULTS_DIR / "aspect_eval.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    cl.to_csv(RESULTS_DIR / "aspect_clauses_test.csv", index=False)
    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("gold_")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    a = ap.parse_args()
    if a.train:
        _cmd_train()
    if a.evaluate:
        _cmd_evaluate()
    if not (a.train or a.evaluate):
        for t in ["Pengiriman cepat, tapi barangnya rusak dan seller tidak respon.",
                  "Pakingnya rapi bgt, hrga murah, mantap"]:
            print(t)
            for c in analyse_review(t, FastTextAspects() if FASTTEXT_PATH.exists() else None):
                print("   ", c)

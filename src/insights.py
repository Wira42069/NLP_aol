"""Seller insights: turn clause-level (aspect, emotion) predictions into plain-language priorities.

Input is the clause table produced by ``inference.analyse_dataframe`` (one row per clause with
``review_id``, ``aspect``, ``emotion``, ``confidence``, ``clause``). Every sentence this module writes is
computed from those rows - no numbers are invented - and each priority comes with example clauses so
the seller can check the evidence instead of trusting a percentage blindly.
"""
from __future__ import annotations

import pandas as pd

from aspects import ASPECTS, NO_ASPECT

EMOTION_ORDER = ["anger", "fear", "happy", "love", "sadness"]
NEGATIVE_EMOTIONS = ("anger", "fear", "sadness")
POSITIVE_EMOTIONS = ("happy", "love")

# What each negative emotion usually means for a seller (used to phrase the advice)
EMOTION_HINT = {
    "anger": "customers feel wronged (broken promise, rude/no response) - reply and fix fast",
    "fear": "customers are worried or unsure (authenticity, whether it will arrive/work) - reassure and clarify",
    "sadness": "customers are disappointed (expectation not met) - check the product description and quality",
}
EMOTION_HINT_ID = {
    "anger": "pembeli merasa dirugikan (janji tidak ditepati, respon kasar/tidak ada) - balas dan perbaiki segera",
    "fear": "pembeli khawatir atau ragu (keaslian, apakah barang sampai/berfungsi) - yakinkan dan jelaskan",
    "sadness": "pembeli kecewa (harapan tidak terpenuhi) - periksa deskripsi dan kualitas produk",
}
EMOTION_NAME_ID = {"anger": "marah", "fear": "takut", "happy": "senang", "love": "cinta", "sadness": "sedih"}
ASPECT_NAME_ID = {"Shipping/Delivery": "Pengiriman", "Product Quality": "Kualitas Produk", "Packaging": "Kemasan",
                  "Pricing": "Harga", "Seller Service": "Pelayanan Penjual"}


def explode_aspects(clauses: pd.DataFrame) -> pd.DataFrame:
    """One row per (clause, aspect). A clause such as "packing rapi, harga murah" that mentions two aspects
    counts for both, not only for its primary aspect. Uses ``all_aspects`` (comma-separated) when present."""
    if "all_aspects" not in clauses.columns or clauses.empty:
        return clauses
    out = clauses.copy()
    out["aspect"] = [[a.strip() for a in str(s).split(",") if a.strip()] or [NO_ASPECT]
                     for s in out["all_aspects"].fillna("")]
    return out.explode("aspect").reset_index(drop=True)


def aspect_emotion_matrix(clauses: pd.DataFrame, include_no_aspect: bool = False) -> pd.DataFrame:
    """Counts of aspect mentions (rows) x emotion of the clause (columns)."""
    rows = ASPECTS + ([NO_ASPECT] if include_no_aspect else [])
    clauses = explode_aspects(clauses)
    data = clauses if include_no_aspect else clauses[clauses["aspect"] != NO_ASPECT]
    if data.empty:
        return pd.DataFrame(0, index=rows, columns=EMOTION_ORDER)
    mat = pd.crosstab(data["aspect"], data["emotion"])
    return mat.reindex(index=rows, columns=EMOTION_ORDER, fill_value=0).fillna(0).astype(int)


def aspect_summary(clauses: pd.DataFrame, min_mentions: int = 3) -> pd.DataFrame:
    """One row per aspect: reviews mentioning it, negative share, dominant negative emotion."""
    clauses = explode_aspects(clauses)
    data = clauses[clauses["aspect"] != NO_ASPECT]
    out = []
    for aspect in ASPECTS:
        g = data[data["aspect"] == aspect]
        if g.empty:
            continue
        # count each review once per aspect, using its most negative clause about the aspect
        per_review = g.assign(neg=g["emotion"].isin(NEGATIVE_EMOTIONS)).groupby("review_id")
        n_reviews = per_review.ngroups
        neg_reviews = int(per_review["neg"].any().sum())
        neg = g[g["emotion"].isin(NEGATIVE_EMOTIONS)]
        out.append({
            "aspect": aspect,
            "reviews_mentioning": n_reviews,
            "negative_reviews": neg_reviews,
            "negative_share": neg_reviews / n_reviews,
            "positive_share": 1 - neg_reviews / n_reviews,
            "top_negative_emotion": neg["emotion"].value_counts().idxmax() if len(neg) else "",
            "enough_data": n_reviews >= min_mentions,
        })
    return pd.DataFrame(out)


def evidence(clauses: pd.DataFrame, aspect: str, emotions=NEGATIVE_EMOTIONS, k: int = 3) -> list[str]:
    clauses = explode_aspects(clauses)
    g = clauses[(clauses["aspect"] == aspect) & clauses["emotion"].isin(emotions)]
    return g.sort_values("confidence", ascending=False)["clause"].drop_duplicates().head(k).tolist()


def priorities(clauses: pd.DataFrame, min_mentions: int = 3, top_n: int = 3, lang: str = "en") -> list[dict]:
    """Aspects ranked by share of negative reviews (ties -> more negative reviews first). ``lang``: "en" or "id"."""
    summ = aspect_summary(clauses, min_mentions)
    if summ.empty:
        return []
    summ = summ[summ["enough_data"] & (summ["negative_reviews"] > 0)]
    summ = summ.sort_values(["negative_share", "negative_reviews"], ascending=False).head(top_n)
    out = []
    for _, r in summ.iterrows():
        emo = r["top_negative_emotion"]
        if lang == "id":
            text = (f"**{ASPECT_NAME_ID.get(r['aspect'], r['aspect'])}** - {r['negative_share']:.0%} dari "
                    f"{r['reviews_mentioning']} ulasan yang menyebutnya bernada negatif (terutama "
                    f"*{EMOTION_NAME_ID.get(emo, emo)}*: {EMOTION_HINT_ID.get(emo, '')}).")
        else:
            text = (f"**{r['aspect']}** - {r['negative_share']:.0%} of the {r['reviews_mentioning']} reviews that "
                    f"mention it are negative (mostly *{emo}*: {EMOTION_HINT.get(emo, '')}).")
        out.append({"aspect": r["aspect"], "text": text, "evidence": evidence(clauses, r["aspect"])})
    return out


def strengths(clauses: pd.DataFrame, min_mentions: int = 3, lang: str = "en") -> list[dict]:
    summ = aspect_summary(clauses, min_mentions)
    if summ.empty:
        return []
    summ = summ[summ["enough_data"]].sort_values(["positive_share", "reviews_mentioning"], ascending=False)
    out = []
    for _, r in summ.head(1).iterrows():
        if r["positive_share"] <= 0:
            continue
        text = (f"**{ASPECT_NAME_ID.get(r['aspect'], r['aspect'])}** adalah keunggulan Anda: "
                f"{r['positive_share']:.0%} dari {r['reviews_mentioning']} ulasan yang menyebutnya bernada senang "
                "atau cinta." if lang == "id" else
                f"**{r['aspect']}** is your strongest point: {r['positive_share']:.0%} of the "
                f"{r['reviews_mentioning']} reviews that mention it are happy or love.")
        out.append({
            "aspect": r["aspect"],
            "text": text,
            "evidence": evidence(clauses, r["aspect"], POSITIVE_EMOTIONS),
        })
    return out

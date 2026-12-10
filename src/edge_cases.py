"""Automated edge-case checks (report section 8.1) and the demo-review check table (section 8.2).

Part 1 feeds unusual single reviews to the analyser (empty, emoji-only, 500 words, English, numbers...) and
unusual CSV files to the upload path (``read_review_csv`` -> ``guess_text_column`` -> ``analyse_dataframe``,
the same functions the app calls). Every case records what the system did and whether that matches the
expected behaviour written next to it. Output: results/edge_case_tests.json.

Part 2 runs the Seller Dashboard analysis on the 50 demo reviews and writes one row per review with the
predicted emotion and aspects, plus the dashboard's priorities with their evidence, to
results/demo_verification.csv / .json. The ``team_*`` columns are left empty: whether the predictions
and priorities match what the reviews say is for a person to judge by reading them.

    python src/edge_cases.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import RESULTS_DIR  # noqa: E402
from inference import EMOTIONS, analyse_dataframe, guess_text_column, load_analyzer, read_review_csv  # noqa: E402
from insights import priorities, strengths  # noqa: E402

DEMO_CSV = ROOT / "data" / "demo_reviews.csv"

_SENTENCES = [
    "Barangnya sampai dalam keadaan baik dan dibungkus rapi pakai bubble wrap.",
    "Pengirimannya agak lama karena kurir sempat salah alamat dua kali.",
    "Kualitas bahannya lumayan tebal tapi jahitannya ada yang lepas di bagian lengan.",
    "Penjualnya ramah dan cepat membalas chat waktu saya tanya ukuran.",
    "Harganya sedikit lebih mahal dari toko lain tapi masih wajar untuk kualitas segini.",
    "Warnanya agak beda dengan foto, lebih gelap sedikit.",
    "Semoga ke depannya pengemasan bisa lebih diperhatikan lagi.",
]


def long_review(n_words: int = 500) -> str:
    words: list[str] = []
    i = 0
    while len(words) < n_words:
        words += _SENTENCES[i % len(_SENTENCES)].split()
        i += 1
    return " ".join(words[:n_words])


SINGLE_CASES = [
    # (name, text, expectation)
    ("empty string", "", "no crash; the app shows 'Enter a review' and makes no prediction"),
    ("whitespace only", "   \n\t ", "no crash; treated like empty in the app"),
    ("emoji only", "😍😍😍👍", "no crash; flagged (no words), not shown as a confident label"),
    ("punctuation only", "!!!???...", "no crash; flagged (no words)"),
    ("numbers only", "12345 0812 3456 99", "no crash; flagged (no words)"),
    ("500-word review", long_review(500), "no crash; split into many clauses with several aspects"),
    ("single 5,000-character token", "a" * 5000, "no crash"),
    ("English negative", "The product arrived broken and the seller never replied. Very disappointed.",
     "no crash; out of domain (training data is Indonesian), so low confidence is acceptable"),
    ("English positive", "Great product, fast delivery, will buy again!",
     "no crash; out of domain, so low confidence is acceptable"),
    ("code-switched", "Barangnya bagus banget, but the delivery was so slow",
     "no crash; at least two clauses (product, shipping)"),
    ("URL + HTML entities", "Cek https://tokopedia.com/abc &amp; <b>bagus</b> murah banget",
     "no crash"),
    ("repeated letters", "BAGUSSSSS BANGETTTT MANTAPPPP", "no crash; positive emotion"),
]


def _csv(text: str, enc: str = "utf-8") -> bytes:
    return text.encode(enc)


CSV_CASES = [
    # (name, raw bytes, expectation, expect_error)
    ("comma, UTF-8, 'Customer Review' column",
     _csv('Customer Review,rating\n"Bagus, cepat sampai",5\nJelek banget,1\n'),
     "read 2 rows; picks 'Customer Review'", False),
    ("semicolon, Latin-1, 'ulasan' column",
     _csv("id;ulasan\n1;Barang sesuai, pengiriman cepat. Terima kasih kakak\n2;Kecewa, kualitas buruk\n",
          "latin-1"),
     "read 2 rows; picks 'ulasan'", False),
    ("UTF-8 with BOM (Excel export)", b"\xef\xbb\xbfreview\nMantap\nKecewa berat\n",
     "BOM removed from the column name; picks 'review'", False),
    ("no recognisable column name",
     _csv("id,rating,komentar_pembeli\n1,5,Barangnya bagus dan cepat sampai\n2,1,Rusak dan seller tidak respon\n"),
     "picks the column with the longest text ('komentar_pembeli')", False),
    ("numbers only", _csv("id,rating\n1,5\n2,1\n"),
     "no crash; rows without letters are flagged for a human look", False),
    ("one column, unquoted commas", _csv("review\nbagus, murah\nrusak; kecewa\n"),
     "2 rows; commas and semicolons inside a review do not split it", False),
    ("empty cells in the text column", _csv("review\nBagus\n\nJelek\n"),
     "no crash; empty rows are analysed as empty text", False),
    ("quoted newline inside a review", _csv('review\n"Barang bagus.\nPengiriman lama."\nOke\n'),
     "the review with a line break stays one row", False),
    ("header only", _csv("review\n"), "a clear error message (no rows)", True),
    ("empty file", b"", "a clear error message (empty file)", True),
]


def _summ(res: dict) -> dict:
    return {"emotion": res["emotion"], "confidence": res["confidence"], "band": res["band"],
            "mixed": bool(res["mixed"]), "no_words": bool(res["no_words"]), "n_clauses": len(res["clauses"]),
            "aspects": sorted({a for c in res["clauses"] for a in c.get("all", [])}),
            "explanation_tokens": len((res.get("explanation") or {}).get("tokens", []))}


def run_single(an) -> list[dict]:
    out = []
    for name, text, expect in SINGLE_CASES:
        row = {"group": "single review", "case": name, "input_preview": text[:80], "input_chars": len(text),
               "expected": expect}
        t0 = time.perf_counter()
        try:
            r = _summ(an.analyse(text))
            row.update(r, error=None)
        except Exception as exc:  # noqa: BLE001 - recording failures is the point
            row.update(error=f"{type(exc).__name__}: {exc}")
        row["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        has_words = any(ch.isalpha() for ch in text)
        flagged = row.get("error") is None and (row["mixed"] or row["band"] == "low" or row["no_words"])
        ok = row["error"] is None
        if name == "500-word review":
            ok = ok and row["n_clauses"] >= 5 and len(row["aspects"]) >= 2
        elif name == "code-switched":
            ok = ok and row["n_clauses"] >= 2
        elif name == "repeated letters":
            ok = ok and row["emotion"] in ("happy", "love")
        elif not has_words and text.strip():
            ok = ok and flagged
        row["flagged_low_or_mixed"] = flagged
        row["passed"] = bool(ok)
        out.append(row)
    return out


def run_csv(an) -> list[dict]:
    out = []
    for name, raw, expect, expect_error in CSV_CASES:
        row = {"group": "CSV upload", "case": name, "expected": expect}
        try:
            df = read_review_csv(raw)
            col = guess_text_column(df)
            reviews, clauses = analyse_dataframe(df, col, an)
            row.update(error=None, rows=len(df), columns=[str(c) for c in df.columns], text_column=str(col),
                       emotions=reviews["emotion"].tolist(), n_clauses=len(clauses),
                       flagged_for_human_look=reviews["mixed_or_uncertain"].astype(bool).tolist())
        except Exception as exc:  # noqa: BLE001
            row.update(error=f"{type(exc).__name__}: {exc}")
        if expect_error:
            ok = row["error"] is not None and type(row["error"]) is str and row["error"].startswith("ValueError")
        else:
            ok = row["error"] is None
            want = {"comma, UTF-8, 'Customer Review' column": "Customer Review",
                    "semicolon, Latin-1, 'ulasan' column": "ulasan",
                    "UTF-8 with BOM (Excel export)": "review",
                    "no recognisable column name": "komentar_pembeli",
                    "one column, unquoted commas": "review",
                    "empty cells in the text column": "review",
                    "quoted newline inside a review": "review"}.get(name)
            if want:
                ok = ok and row["text_column"] == want
            if name in ("quoted newline inside a review", "one column, unquoted commas"):
                ok = ok and row["rows"] == 2
            if name == "numbers only":
                ok = ok and all(row["flagged_for_human_look"])
        row["passed"] = bool(ok)
        out.append(row)
    return out


def demo_check(an) -> dict:
    df = pd.read_csv(DEMO_CSV)
    col = guess_text_column(df)
    reviews, clauses = analyse_dataframe(df, col, an)
    asp = clauses.groupby("review_id")["all_aspects"].apply(
        lambda s: ", ".join(dict.fromkeys(a for x in s for a in str(x).split(", ") if a)))
    table = reviews[["review_id", "review", "emotion", "second_emotion", "confidence", "mixed_or_uncertain"]].copy()
    table["aspects"] = table["review_id"].map(asp).fillna("")
    table["team_emotion_ok (y/n)"] = ""
    table["team_aspects_ok (y/n)"] = ""
    table.to_csv(RESULTS_DIR / "demo_verification.csv", index=False)
    pri = priorities(clauses)
    summary = {
        "reviews": int(len(reviews)),
        "negative_share": round(float(reviews["polarity"].eq("negative").mean()), 4),
        "flagged_for_human_look": int(reviews["mixed_or_uncertain"].sum()),
        "emotion_counts": reviews["emotion"].value_counts().reindex(EMOTIONS, fill_value=0).astype(int).to_dict(),
        "priorities": [{"aspect": p["aspect"], "text": p["text"], "evidence": p["evidence"]} for p in pri],
        "strengths": [{"aspect": s["aspect"], "text": s["text"], "evidence": s["evidence"]} for s in strengths(clauses)],
        "team_check": "TODO (team): read data/demo_reviews.csv and fill the team_* columns in "
                      "results/demo_verification.csv; say whether the priorities match the reviews.",
    }
    (RESULTS_DIR / "demo_verification.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                       encoding="utf-8")
    return summary


def main() -> int:
    an = load_analyzer()
    cases = run_single(an) + run_csv(an)
    passed = sum(c["passed"] for c in cases)
    report = {"passed": passed, "total": len(cases), "cases": cases}
    (RESULTS_DIR / "edge_case_tests.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)),
        encoding="utf-8")
    for c in cases:
        detail = c.get("error") or (f"{c.get('emotion')} {c.get('confidence')} {c.get('band')}"
                                    f"{' mixed' if c.get('mixed') else ''} clauses={c.get('n_clauses')}"
                                    if c["group"] == "single review" else
                                    f"rows={c.get('rows')} col={c.get('text_column')!r} emotions={c.get('emotions')}")
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['group']:13s} {c['case']:40s} {detail}")
    print(f"\n{passed}/{len(cases)} edge cases behave as expected -> results/edge_case_tests.json")
    s = demo_check(an)
    print(f"\nDemo reviews: {s['reviews']} | negative share {s['negative_share']:.0%} | "
          f"flagged {s['flagged_for_human_look']}")
    for p in s["priorities"]:
        print(" priority:", p["text"], "| evidence:", p["evidence"])
    for p in s["strengths"]:
        print(" strength:", p["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Near-duplicate leakage audit (report section 3.5).

De-duplication (data_loader.fuzzy_deduplicate) hashes whitespace tokens with punctuation attached, so
"Barang bagus!" and "barang bagus" share no token and both survive. This audit re-hashes the de-duplicated
corpus with punctuation stripped and finds the pairs it would still call near-duplicates (MinHash LSH,
threshold 0.85, confirmed with the exact Jaccard similarity of the token sets). It reports:

  * how many such pairs remain, and how many cross the train+val / test boundary (possible leakage);
  * whether the two reviews of a pair carry the same emotion label (label noise check);
  * the deployed model's test Macro-F1 with the leaked test reviews removed, using its saved test
    predictions (no new model is fitted and nothing is tuned on the result).

The dataset itself is not changed (that would change every number in the report); the audit only measures
how much the remaining duplicates could have inflated the test score.
Outputs: results/leakage_audit.json, results/leakage_pairs.csv.      python src/leakage_audit.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import RESULTS_DIR, load_dataset_and_split  # noqa: E402
from eval_utils import bootstrap_macro_f1  # noqa: E402

THRESHOLD = 0.85
_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(str(text).lower()))


def main() -> int:
    df, split, _ = load_dataset_and_split()
    test_ids = set(split["test"])
    df = df.reset_index(drop=True)
    toks = [tokens(t) for t in df["text"]]
    lsh = MinHashLSH(threshold=THRESHOLD, num_perm=128)
    hashes = []
    for i, ts in enumerate(toks):
        m = MinHash(num_perm=128)
        for w in ts:
            m.update(w.encode("utf8"))
        hashes.append(m)
        lsh.insert(str(i), m)

    pairs = set()
    for i, m in enumerate(hashes):
        for j in map(int, lsh.query(m)):
            if j > i and toks[i] and toks[j]:
                jac = len(toks[i] & toks[j]) / len(toks[i] | toks[j])
                if jac >= THRESHOLD:
                    pairs.add((i, j, round(jac, 3)))
    rows = []
    for i, j, jac in sorted(pairs):
        a, b = df.loc[i], df.loc[j]
        sa, sb = ("test" if a["id"] in test_ids else "train+val"), ("test" if b["id"] in test_ids else "train+val")
        rows.append({"id_a": int(a["id"]), "id_b": int(b["id"]), "split_a": sa, "split_b": sb,
                     "crosses_split": sa != sb, "jaccard": jac, "same_label": a["emotion"] == b["emotion"],
                     "label_a": a["emotion"], "label_b": b["emotion"], "text_a": a["text"], "text_b": b["text"],
                     "tokens_a": len(toks[i])})
    pairs_df = pd.DataFrame(rows)
    pairs_df.to_csv(RESULTS_DIR / "leakage_pairs.csv", index=False)

    cross = pairs_df[pairs_df["crosses_split"]] if len(pairs_df) else pairs_df
    leaked_test = set()
    for _, r in cross.iterrows():
        leaked_test.add(r["id_a"] if r["split_a"] == "test" else r["id_b"])
    pred = pd.read_csv(RESULTS_DIR / "predictions_final_test.csv")
    full = f1_score(pred["true"], pred["pred"], average="macro")
    kept = pred[~pred["id"].isin(leaked_test)]
    clean = f1_score(kept["true"], kept["pred"], average="macro")
    lo, hi = bootstrap_macro_f1(kept["true"].to_numpy(), kept["pred"].to_numpy())
    leaked = pred[pred["id"].isin(leaked_test)]

    out = {
        "method": f"MinHash LSH on punctuation-stripped lowercase token sets, threshold {THRESHOLD}, "
                  "confirmed by exact Jaccard",
        "reviews": int(len(df)),
        "near_duplicate_pairs": int(len(pairs_df)),
        "pairs_within_train_val": int(((pairs_df["split_a"] == "train+val") & (pairs_df["split_b"] == "train+val")).sum()) if len(pairs_df) else 0,
        "pairs_within_test": int(((pairs_df["split_a"] == "test") & (pairs_df["split_b"] == "test")).sum()) if len(pairs_df) else 0,
        "pairs_crossing_split": int(len(cross)),
        "pairs_with_different_labels": int((~pairs_df["same_label"]).sum()) if len(pairs_df) else 0,
        "median_tokens_in_pair": float(pairs_df["tokens_a"].median()) if len(pairs_df) else None,
        "test_reviews_with_a_train_val_near_duplicate": len(leaked_test),
        "leaked_test_reviews_model_accuracy": round(float((leaked["true"] == leaked["pred"]).mean()), 4) if len(leaked) else None,
        "deployed_test_macro_f1_all": round(float(full), 4),
        "deployed_test_macro_f1_without_leaked": round(float(clean), 4),
        "deployed_test_macro_f1_without_leaked_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "test_reviews_without_leaked": int(len(kept)),
    }
    (RESULTS_DIR / "leakage_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    if len(cross):
        print(cross[["jaccard", "label_a", "label_b", "text_a", "text_b"]].head(15).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

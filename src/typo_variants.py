"""Robustness to different *kinds* of typos (report section 6.3).

The main robustness curve (train_final.py) uses one noise type: dropping a vowel or repeating a letter.
Real marketplace typing has other errors too. This script corrupts 20 % of the words in each test review
with one kind at a time and measures Macro-F1 (mean of 3 random draws):

  vowel/repeat   the original noise: drop a vowel or repeat a letter       (bagus -> bgus, baguss)
  keyboard       replace one letter by a QWERTY neighbour                  (bagus -> bahus)
  transposition  swap two adjacent letters                                 (bagus -> bgaus)
  missing space  join the word to the next one                             (barang bagus -> barangbagus)
  phonetic       Indonesian sound-alike spellings: f<->p, v->f, z->j, sy->s, kh->h, q->k, x->ks
                 (positif -> fositif, video -> fideo)
  mixed          a random kind for each corrupted word

Models: the deployed model, the B0 baseline (refitted on train+val exactly as in train_final.py) and,
with --indobert, the fine-tuned IndoBERT (slow on CPU; results are cached on disk).
Output: results/typo_variants.csv.     python src/typo_variants.py [--indobert]
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import EMOTIONS, RESULTS_DIR, SEED, inject_indonesian_typos, load_dataset_and_split  # noqa: E402
from experiments import Config, build_pipeline  # noqa: E402

RATE = 0.2
DRAWS = 3
_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
NEIGHBOURS: dict[str, str] = {}
for r, row in enumerate(_ROWS):
    for c, ch in enumerate(row):
        near = [row[c - 1] if c > 0 else "", row[c + 1] if c + 1 < len(row) else ""]
        for rr in (r - 1, r + 1):
            if 0 <= rr < len(_ROWS):
                near += [_ROWS[rr][cc] for cc in (c - 1, c, c + 1) if 0 <= cc < len(_ROWS[rr])]
        NEIGHBOURS[ch] = "".join(n for n in near if n)
PHONETIC = [("f", "p"), ("p", "f"), ("v", "f"), ("z", "j"), ("sy", "s"), ("kh", "h"), ("q", "k"), ("x", "ks")]


def _keep_case(src: str, new: str) -> str:
    return new.upper() if src.isupper() else new


def keyboard(w: str, rng: random.Random) -> str:
    pos = [i for i, ch in enumerate(w) if ch.lower() in NEIGHBOURS]
    if not pos:
        return w
    i = rng.choice(pos)
    return w[:i] + _keep_case(w[i], rng.choice(NEIGHBOURS[w[i].lower()])) + w[i + 1:]


def transposition(w: str, rng: random.Random) -> str:
    pos = [i for i in range(len(w) - 1) if w[i].isalpha() and w[i + 1].isalpha() and w[i] != w[i + 1]]
    if not pos:
        return w
    i = rng.choice(pos)
    return w[:i] + w[i + 1] + w[i] + w[i + 2:]


def phonetic(w: str, rng: random.Random) -> str:
    options = [(a, b) for a, b in PHONETIC if a in w.lower()]
    if not options:
        return w
    a, b = rng.choice(options)
    i = w.lower().index(a)
    return w[:i] + _keep_case(w[i:i + len(a)], b) + w[i + len(a):]


def vowel_repeat(w: str, rng: random.Random) -> str:
    random.seed(rng.random())  # inject_indonesian_typos uses the global RNG
    return inject_indonesian_typos(w, noise_level=1.0)


WORD_KINDS = {"vowel/repeat": vowel_repeat, "keyboard": keyboard, "transposition": transposition,
              "phonetic": phonetic}


def corrupt(text: str, kind: str, rng: random.Random, rate: float = RATE) -> str:
    words = str(text).split()
    out: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if rng.random() < rate:
            k = rng.choice(list(WORD_KINDS) + ["missing space"]) if kind == "mixed" else kind
            if k == "missing space":
                if i + 1 < len(words):
                    out.append(w + words[i + 1])
                    i += 2
                    continue
            else:
                w = WORD_KINDS[k](w, rng)
        out.append(w)
        i += 1
    return " ".join(out)


KINDS = ["vowel/repeat", "keyboard", "transposition", "missing space", "phonetic", "mixed"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indobert", action="store_true", help="also run fine-tuned IndoBERT (slow on CPU)")
    args = ap.parse_args(argv)

    df, split, _ = load_dataset_and_split()
    trval = df[df["id"].isin(set(split["train"]) | set(split["val"]))]
    test = df[df["id"].isin(split["test"])]
    texts, y = test["text"].tolist(), test["emotion"].to_numpy()

    b0 = build_pipeline(Config()).fit(trval["text"].tolist(), trval["emotion"])
    models = {"deployed": joblib.load(ROOT / "models" / "emotion_model.joblib"), "b0": b0}
    if args.indobert:
        from train_final import FineTunedModel
        models["indobert_finetuned"] = FineTunedModel(ROOT / "models" / "indobert_base_finetuned")

    def f1(model, tx) -> float:
        p = model.predict_proba(tx)
        labels = np.array(EMOTIONS) if not hasattr(model, "classes_") else np.array(model.classes_)
        return f1_score(y, labels[p.argmax(1)], average="macro")

    rows = []
    clean = {k: f1(m, texts) for k, m in models.items()}
    for k in models:
        rows.append({"model": k, "kind": "clean", "rate": 0.0, "macro_f1": round(clean[k], 4), "std": 0.0,
                     "retained": 1.0, "words_changed_pct": 0.0})
    for kind in KINDS:
        variants = []
        for d in range(DRAWS):
            rng = random.Random(SEED + 7919 * d + KINDS.index(kind))
            variants.append([corrupt(t, kind, rng) for t in texts])
        changed = np.mean([np.mean([a != b for a, b in zip(texts, v)]) for v in variants])
        for k, m in models.items():
            f1s = [f1(m, v) for v in variants]
            rows.append({"model": k, "kind": kind, "rate": RATE, "macro_f1": round(float(np.mean(f1s)), 4),
                         "std": round(float(np.std(f1s, ddof=1)), 4),
                         "retained": round(float(np.mean(f1s)) / clean[k], 3),
                         "reviews_changed_pct": round(float(changed), 3)})
            print(f"{kind:14s} {k:20s} {np.mean(f1s):.4f} ({np.mean(f1s) / clean[k]:.1%} of clean)", flush=True)
    res = pd.DataFrame(rows).drop(columns=["words_changed_pct"], errors="ignore")
    out = RESULTS_DIR / "typo_variants.csv"
    if out.exists() and not args.indobert:  # keep IndoBERT rows from an earlier --indobert run
        old = pd.read_csv(out)
        res = pd.concat([res, old[old["model"] == "indobert_finetuned"]], ignore_index=True)
    res.to_csv(out, index=False)
    print(res.pivot(index="kind", columns="model", values="macro_f1").to_string())
    for kind in ["keyboard", "phonetic"]:
        rng = random.Random(1)
        print(f"example {kind}: {corrupt('Barang positif bagus, video sesuai. Pengiriman cepat!', kind, rng, 0.6)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

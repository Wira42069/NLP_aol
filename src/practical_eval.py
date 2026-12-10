"""Score the practical evaluations described in docs/user_feedback.md.

    python src/practical_eval.py --make-templates   # create the blank recording sheets (done once)
    python src/practical_eval.py --study            # SUS + task success + Likert items
    python src/practical_eval.py --agreement        # Cohen's kappa: human-human, human-gold, model-gold

The sheets are filled by the team during real sessions. This script never fills them; if they are
empty it says so and writes nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data"
RESULTS = ROOT / "results"
STUDY = DATA / "user_study_responses.csv"
AGREE = DATA / "human_agreement_sample.csv"
EMOTIONS = ["anger", "fear", "happy", "love", "sadness"]
TASKS = ["T1", "T2", "T3", "T4", "T5"]
STUDY_COLUMNS = (["participant_id", "role", "date", "session_by"]
                 + [f"{t}_success(yes/partial/no)" for t in TASKS] + [f"{t}_seconds" for t in TASKS]
                 + [f"SUS{i}" for i in range(1, 11)] + ["U1", "U2", "U3", "U4", "O1", "O2", "O3", "O4", "observations"])


def sus_score(row: pd.Series) -> float:
    """Brooke (1996): odd items contribute (x-1), even items (5-x); the sum is multiplied by 2.5."""
    s = sum((row[f"SUS{i}"] - 1) if i % 2 else (5 - row[f"SUS{i}"]) for i in range(1, 11))
    return 2.5 * s


def make_templates() -> None:
    if not STUDY.exists():
        pd.DataFrame(columns=STUDY_COLUMNS).to_csv(STUDY, index=False)
        print(f"Wrote {STUDY.relative_to(ROOT)}")
    if not AGREE.exists():
        from data_loader import load_dataset_and_split

        _, _, sub = load_dataset_and_split()
        test = sub["test"]
        sample = (test.groupby("emotion", group_keys=False).apply(lambda g: g.sample(8, random_state=11))
                  .sample(frac=1.0, random_state=11))
        pd.DataFrame({"id": sample["id"], "text": sample["text"], "annotator_1": "", "annotator_2": ""}).to_csv(
            AGREE, index=False)
        print(f"Wrote {AGREE.relative_to(ROOT)} (40 test reviews, 8 per gold emotion; labels hidden)")


def score_study() -> None:
    df = pd.read_csv(STUDY) if STUDY.exists() else pd.DataFrame()
    df = df.dropna(subset=[f"SUS{i}" for i in range(1, 11)]) if len(df) else df
    if df.empty:
        print("No completed sessions in data/user_study_responses.csv yet - run the study first.")
        return
    df["SUS"] = df.apply(sus_score, axis=1)
    out = {
        "participants": int(len(df)),
        "roles": df["role"].value_counts().to_dict(),
        "sus_mean": round(float(df["SUS"].mean()), 1),
        "sus_sd": round(float(df["SUS"].std(ddof=1)), 1) if len(df) > 1 else None,
        "sus_per_participant": dict(zip(df["participant_id"].astype(str), df["SUS"].round(1))),
        "task_success": {t: df[f"{t}_success(yes/partial/no)"].astype(str).str.lower().value_counts().to_dict()
                         for t in TASKS},
        "task_median_seconds": {t: (float(np.nanmedian(pd.to_numeric(df[f"{t}_seconds"], errors="coerce")))
                                    if pd.to_numeric(df[f"{t}_seconds"], errors="coerce").notna().any() else None)
                                for t in TASKS},
        "likert_means": {u: round(float(pd.to_numeric(df[u], errors="coerce").mean()), 2) for u in ["U1", "U2", "U3", "U4"]},
        "note": "SUS 68 is the commonly cited average; with 3-5 participants treat all numbers as indicative.",
    }
    (RESULTS / "user_study_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def score_agreement() -> None:
    if not AGREE.exists():
        print("Run --make-templates first.")
        return
    a = pd.read_csv(AGREE)
    done = a[a["annotator_1"].isin(EMOTIONS) & a["annotator_2"].isin(EMOTIONS)]
    if done.empty:
        print("No double-annotated rows in data/human_agreement_sample.csv yet.")
        return
    from data_loader import load_dataset_and_split

    df, _, _ = load_dataset_and_split()
    gold = df.set_index("id").loc[done["id"], "emotion"].to_numpy()
    pred_path = RESULTS / "predictions_final_test.csv"
    model = pd.read_csv(pred_path).set_index("id").loc[done["id"], "pred"].to_numpy() if pred_path.exists() else None
    h1, h2 = done["annotator_1"].to_numpy(), done["annotator_2"].to_numpy()
    out = {
        "reviews_double_annotated": int(len(done)),
        "kappa_human1_vs_human2": round(cohen_kappa_score(h1, h2), 3),
        "agreement_human1_vs_human2": round(float((h1 == h2).mean()), 3),
        "kappa_human1_vs_gold": round(cohen_kappa_score(h1, gold), 3),
        "kappa_human2_vs_gold": round(cohen_kappa_score(h2, gold), 3),
    }
    if model is not None:
        out["kappa_model_vs_gold_same_reviews"] = round(cohen_kappa_score(model, gold), 3)
        out["accuracy_model_vs_gold_same_reviews"] = round(float((model == gold).mean()), 3)
        out["kappa_model_vs_human_majority_where_humans_agree"] = (
            round(cohen_kappa_score(model[h1 == h2], h1[h1 == h2]), 3) if (h1 == h2).sum() > 5 else None)
    (RESULTS / "human_agreement.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-templates", action="store_true")
    ap.add_argument("--study", action="store_true")
    ap.add_argument("--agreement", action="store_true")
    args = ap.parse_args()
    if args.make_templates:
        make_templates()
    if args.study:
        score_study()
    if args.agreement:
        score_agreement()
    if not (args.make_templates or args.study or args.agreement):
        ap.print_help()

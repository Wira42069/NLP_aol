"""Small terminal helper for the team's manual labelling. It only records what a person types.

It shows one unlabelled row at a time, checks the answer against the allowed values, and saves the CSV
after every answer, so you can stop with `q` at any time and continue later (labelled rows are skipped).

    python src/label_helper.py aspects   --annotator NAME   # data/aspect_gold.csv  (gold_aspects)
    python src/label_helper.py agreement --annotator 1      # data/human_agreement_sample.csv (annotator_1)
    python src/label_helper.py agreement --annotator 2      #   ... (annotator_2; label blind, alone)
    python src/label_helper.py errors                       # results/errors.csv (error_category)
    python src/label_helper.py noise                        # results/label_noise_candidates.csv
    python src/label_helper.py demo                         # results/demo_verification.csv (team_* columns)

Answers: the number of an option (several numbers separated by spaces for aspects), `0` for "none" where
allowed, `s` to skip a row, `q` to save and quit. Use `--file copy.csv` to try the helper on a copy
first. To avoid anchoring, the agreement and aspect tasks never
show the gold label, the model's prediction or the other annotator's answer.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ASPECTS = ["Shipping/Delivery", "Product Quality", "Packaging", "Pricing", "Seller Service"]
EMOTIONS = ["anger", "fear", "happy", "love", "sadness"]
ERROR_CATEGORIES = ["Sarcasm/Irony", "Ambiguous/Multi-Emotion", "Slang/Spelling Outliers", "Negation",
                    "Annotation Noise", "Domain-specific/Rare words", "Other"]
NOISE_VERDICTS = ["label wrong", "model wrong", "unsure"]
YES_NO = ["y", "n"]


class Skip(Exception):
    pass


class Quit(Exception):
    pass


def parse_answer(raw: str, options: list[str], multi: bool = False, allow_none: bool = False) -> str:
    """Turn a typed answer into the stored value. Raises ValueError for an invalid answer."""
    raw = raw.strip()
    if raw.lower() == "q":
        raise Quit
    if raw.lower() == "s":
        raise Skip
    if allow_none and raw == "0":
        return "No aspect detected" if multi else "none"
    parts = raw.replace(",", " ").split()
    if not parts or not all(p.isdigit() and 1 <= int(p) <= len(options) for p in parts):
        raise ValueError(f"type a number from 1 to {len(options)}")
    if not multi and len(parts) > 1:
        raise ValueError("type one number")
    chosen = list(dict.fromkeys(options[int(p) - 1] for p in parts))
    return ";".join(chosen)


TASKS = {
    "aspects": dict(path=ROOT / "data" / "aspect_gold.csv", column="gold_aspects", options=ASPECTS, multi=True,
                    allow_none=True, show=[],
                    prompt="Which aspects does the review talk about? (numbers, space-separated; 0 = none)"),
    "agreement": dict(path=ROOT / "data" / "human_agreement_sample.csv", column=None, options=EMOTIONS,
                      multi=False, allow_none=False, show=[], prompt="Which emotion fits best? (one number)"),
    "errors": dict(path=ROOT / "results" / "errors.csv", column="error_category", options=ERROR_CATEGORIES,
                   multi=False, allow_none=False, show=["true_emotion", "predicted_emotion", "confidence",
                                                        "auto_detected_phenomena"],
                   prompt="Why did the model get this wrong? (one number)"),
    "noise": dict(path=ROOT / "results" / "label_noise_candidates.csv",
                  column="human_verdict (label wrong / model wrong / unsure)", options=NOISE_VERDICTS,
                  multi=False, allow_none=False, show=["true", "pred", "confidence"],
                  prompt="Is the gold label or the model wrong? (one number)"),
    "demo": dict(path=ROOT / "results" / "demo_verification.csv", column=None, options=YES_NO, multi=False,
                 allow_none=False, show=["emotion", "aspects"], prompt=None),
}


def ask(prompt: str, options: list[str], multi: bool, allow_none: bool) -> str:
    print(prompt)
    for i, o in enumerate(options, 1):
        print(f"  {i}. {o}")
    while True:
        try:
            return parse_answer(input("> "), options, multi, allow_none)
        except ValueError as exc:
            print(f"  ({exc}; s = skip, q = quit)")


def run(task: str, annotator: str | None, file: str | None = None) -> int:
    cfg = TASKS[task]
    path: Path = Path(file) if file else cfg["path"]
    if not path.exists():
        print(f"{path} not found - generate it first (see README, 'Still to do by the team').")
        return 1
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if task == "agreement":
        if annotator not in ("1", "2"):
            print("agreement needs --annotator 1 or --annotator 2")
            return 1
        columns = [f"annotator_{annotator}"]
    elif task == "demo":
        columns = ["team_emotion_ok (y/n)", "team_aspects_ok (y/n)"]
    else:
        columns = [cfg["column"]]
    todo = df.index[(df[columns].apply(lambda c: c.str.strip()) == "").any(axis=1)].tolist()
    print(f"{len(df) - len(todo)} of {len(df)} rows done; {len(todo)} to go. q = save and quit, s = skip.\n")
    for n, i in enumerate(todo, 1):
        row = df.loc[i]
        print("=" * 80)
        print(f"[{n}/{len(todo)}] id {row.get('id', row.get('review_id', i))}")
        print(row.get("text", row.get("review", "")))
        for c in cfg["show"]:
            print(f"  {c}: {row[c]}")
        try:
            if task == "demo":
                df.loc[i, columns[0]] = ask(f"Is the predicted emotion '{row['emotion']}' right? (1 = y, 2 = n)",
                                            YES_NO, False, False)
                df.loc[i, columns[1]] = ask(f"Are the aspects '{row['aspects'] or '(none)'}' right? (1 = y, 2 = n)",
                                            YES_NO, False, False)
            else:
                df.loc[i, columns[0]] = ask(cfg["prompt"], cfg["options"], cfg["multi"], cfg["allow_none"])
                if task == "aspects" and annotator and "annotator" in df.columns:
                    df.loc[i, "annotator"] = annotator
        except Skip:
            continue
        except Quit:
            break
        finally:
            df.to_csv(path, index=False)
    done = int((df[columns].apply(lambda c: c.str.strip()) != "").all(axis=1).sum())
    print(f"\nSaved {path}: {done} of {len(df)} rows labelled.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=sorted(TASKS))
    ap.add_argument("--annotator", help="your name (aspects) or 1 / 2 (agreement)")
    ap.add_argument("--file", help="label a copy instead of the default file (e.g. to try the helper out)")
    args = ap.parse_args(argv)
    return run(args.task, args.annotator, args.file)


if __name__ == "__main__":
    raise SystemExit(main())

"""Systematic experiment suite: baseline vs. experimental conditions, 5-fold cross-validation.

    python src/experiments.py            # all conditions (~10-20 min on a laptop CPU)
    python src/experiments.py --fast     # skip the slow LightGBM condition
    python src/experiments.py --no-cache # ignore models/cv_cache.json and recompute every condition

Design (follows the "Experimental Evaluation" table of the project brief)
-------------------------------------------------------------------------
Every condition is scored on the SAME five stratified folds of the 90 % train+val portion
(``data/processed/split.json -> cv_folds``). The 10 % test set is never touched here; it is scored only after selection,
for the finalists only, in ``src/train_final.py`` (report section 5.3 lists every test-set use).

    B0  Baseline           raw text, TF-IDF word unigrams + Logistic Regression
    E1  Normalised text    raw / cleaned / cleaned+slang / cleaned+slang+stopwords
    E2  Representation     BoW counts, TF-IDF 1-gram, TF-IDF 1-2-gram, char 3-5-gram, word+char union
    E3  Model              Multinomial NB, Complement NB, Logistic Regression, Linear SVM, LightGBM
    E4  Hyper-parameters   regularisation strength C x class weighting
    E5  Training data      10 / 25 / 50 / 75 / 100 % of each training fold (learning curve)
    E6  Contextual embed.  frozen IndoBERT mean-pooled vectors + Logistic Regression
    P2+ Coordinate descent every factor re-chosen with the others fixed at the current best, until no change
    A   Ablation           the final configuration with one component changed at a time

The stages are greedy: each stage keeps the winner of the previous one (by mean CV Macro-F1). Because
factors interact (e.g. text cleaning matters less once character n-grams are used), the search then
continues as coordinate descent (passes P2, P3, ...) until a full pass changes nothing; that converged
configuration is the deployed one. Macro-F1 is the headline metric because the classes are
imbalanced (happy = 33 %, anger = 13 %) and every emotion matters equally to a seller.

Outputs
-------
results/experiments_cv.csv          one row per condition: mean +/- std of every metric
results/experiments_cv_folds.csv    per-fold scores (for significance tests / plots)
results/experiments_selected.json   the configuration chosen at every stage
results/fig_experiments.png         bar chart of all conditions with std error bars
results/fig_learning_curve.png      E5 learning curve
results/fig_ablation.png            A: change in CV Macro-F1 when one component is removed
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import EMOTIONS, RESULTS_DIR, SEED, load_dataset_and_split  # noqa: E402
from preprocess import PRESETS, TextNormalizer  # noqa: E402

MODELS_DIR = ROOT / "models"
CACHE_PATH = MODELS_DIR / "cv_cache.json"  # per-fold scores keyed by configuration (not committed)


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def make_features(kind: str):
    if kind == "bow_1":
        return CountVectorizer(ngram_range=(1, 1), min_df=2)
    if kind == "tfidf_1":
        return TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)
    if kind == "tfidf_12":
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    if kind == "char_35":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    if kind == "word_char":
        return FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
        ])
    raise ValueError(kind)


def make_model(kind: str, C: float = 1.0, class_weight: str | None = None):
    if kind == "logreg":
        return LogisticRegression(C=C, class_weight=class_weight, max_iter=3000)
    if kind == "linsvm":
        return LinearSVC(C=C, class_weight=class_weight)
    if kind == "mnb":
        return MultinomialNB(alpha=0.5)
    if kind == "cnb":
        return ComplementNB(alpha=0.5)
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, class_weight=class_weight,
                              random_state=SEED, verbose=-1, n_jobs=4)
    raise ValueError(kind)


@dataclass(frozen=True)
class Config:
    preset: str = "raw"
    features: str = "tfidf_1"
    model: str = "logreg"
    C: float = 1.0
    class_weight: str | None = None
    train_fraction: float = 1.0

    def label(self) -> str:
        cw = "balanced" if self.class_weight else "none"
        return f"{self.preset} | {self.features} | {self.model}(C={self.C:g}, cw={cw})"

    def key(self) -> str:
        """Cache key: the label plus the training fraction (E5 varies only that)."""
        return f"{self.label()} | frac={self.train_fraction:g}"


def build_pipeline(cfg: Config) -> Pipeline:
    steps = []
    if cfg.preset != "raw":
        steps.append(("normalise", TextNormalizer(cfg.preset)))
    steps.append(("features", make_features(cfg.features)))
    steps.append(("clf", make_model(cfg.model, cfg.C, cfg.class_weight)))
    return Pipeline(steps)


def scores(y_true, y_pred) -> dict:
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }


# --------------------------------------------------------------------------- #
# Cross-validation runner
# --------------------------------------------------------------------------- #
@dataclass
class Runner:
    df: pd.DataFrame
    folds: list[dict]
    use_cache: bool = True
    rows: list[dict] = field(default_factory=list)
    fold_rows: list[dict] = field(default_factory=list)
    cache: dict = field(default_factory=dict)

    def __post_init__(self):
        # The cache is only valid for exactly these folds and this scikit-learn version.
        import sklearn
        blob = json.dumps(self.folds, sort_keys=True) + sklearn.__version__
        self.fingerprint = hashlib.md5(blob.encode()).hexdigest()[:16]
        if self.use_cache and CACHE_PATH.exists():
            stored = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            if stored.get("fingerprint") == self.fingerprint:
                self.cache = stored["entries"]

    def _save_cache(self) -> None:
        CACHE_PATH.parent.mkdir(exist_ok=True)
        CACHE_PATH.write_text(json.dumps({"fingerprint": self.fingerprint, "entries": self.cache}, indent=1),
                              encoding="utf-8")

    def _fold_data(self, fold: dict):
        tr = self.df[self.df["id"].isin(fold["train"])]
        va = self.df[self.df["id"].isin(fold["val"])]
        return tr, va

    def run(self, exp: str, name: str, fit_predict: Callable | None, note: str = "", cfg: Config | None = None,
            cached: dict | None = None) -> float:
        t0 = time.time()
        if cached is not None:
            per_fold, seconds = cached["folds"], cached["seconds"]
        else:
            per_fold = []
            for fold in self.folds:
                tr, va = self._fold_data(fold)
                per_fold.append(scores(va["emotion"], fit_predict(tr, va)))
            seconds = round(time.time() - t0, 1)
        for k, s in enumerate(per_fold):
            self.fold_rows.append({"experiment": exp, "condition": name, "fold": k, **s})
        agg = {"experiment": exp, "condition": name, "note": note,
               "config": cfg.label() if cfg else "", "seconds_5fold": seconds}
        for m in per_fold[0]:
            vals = np.array([f[m] for f in per_fold])
            agg[f"{m}_mean"], agg[f"{m}_std"] = round(vals.mean(), 4), round(vals.std(ddof=1), 4)
        self.rows.append(agg)
        print(f"  {exp:3s} {name:42s} Macro-F1 {agg['macro_f1_mean']:.4f} +/- {agg['macro_f1_std']:.4f} "
              f"| acc {agg['accuracy_mean']:.4f} | {agg['seconds_5fold']:.0f}s{' (cached)' if cached else ''}",
              flush=True)
        if cfg is not None and cached is None:
            self.cache[cfg.key()] = {"folds": per_fold, "seconds": seconds}
            self._save_cache()
        return agg["macro_f1_mean"]

    def run_cfg(self, exp: str, name: str, cfg: Config, note: str = "") -> float:
        if cfg.key() in self.cache:
            return self.run(exp, name, None, note, cfg, cached=self.cache[cfg.key()])

        def fp(tr, va):
            if cfg.train_fraction < 1.0:
                tr, _ = train_test_split(tr, train_size=cfg.train_fraction, stratify=tr["emotion"], random_state=SEED)
            pipe = build_pipeline(cfg)
            pipe.fit(tr["text"].tolist(), tr["emotion"])
            return pipe.predict(va["text"].tolist())
        return self.run(exp, name, fp, note, cfg)


def _best(results: dict) -> str:
    return max(results, key=results.get)


FEATURE_SETS = [("bow_1", "BoW counts (1-gram)"), ("tfidf_1", "TF-IDF word 1-gram"),
                ("tfidf_12", "TF-IDF word 1-2-gram"), ("char_35", "TF-IDF char 3-5-gram"),
                ("word_char", "TF-IDF word 1-2 + char 3-5")]
# The first LR grid was {0.3 ... 30}; its best cell (C=0.3, balanced) lay on the lower edge, so the grid was
# extended downwards (0.03, 0.1) to make sure the optimum is inside the searched range.
C_GRID = {"logreg": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0], "linsvm": [0.1, 0.3, 1.0, 3.0, 10.0]}


def coordinate_pass(R: "Runner", best: Config, tag: str) -> Config:
    """Re-choose every factor with all the others fixed at the current best (one coordinate-descent pass).

    LightGBM is not repeated here: one run takes ~16 min on this laptop and it was 0.024 below LR in E3.
    """
    res = {p: R.run_cfg(tag, f"text = {p}", replace(best, preset=p)) for p in PRESETS}
    best = replace(best, preset=_best(res))
    res = {f: R.run_cfg(tag, f"features = {nice}", replace(best, features=f)) for f, nice in FEATURE_SETS}
    best = replace(best, features=_best(res))
    res = {m: R.run_cfg(tag, f"model = {m}", replace(best, model=m)) for m in ("mnb", "cnb", "logreg", "linsvm")}
    best = replace(best, model=_best(res))
    if best.model in C_GRID:
        res = {(c, cw): R.run_cfg(tag, f"C={c:g}, class_weight={cw or 'none'}", replace(best, C=c, class_weight=cw))
               for c in C_GRID[best.model] for cw in (None, "balanced")}
        c, cw = _best(res)
        best = replace(best, C=c, class_weight=cw)
    return best


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast", action="store_true", help="skip the slow LightGBM condition")
    ap.add_argument("--e6-only", action="store_true", help="re-run only E6 and merge into existing results")
    ap.add_argument("--no-cache", action="store_true",
                    help="recompute every condition (by default per-fold scores are reused from models/cv_cache.json)")
    args = ap.parse_args(argv)

    if args.e6_only:
        df, split, _ = load_dataset_and_split()
        df = df[df["id"].isin(set(split["train"]) | set(split["val"]))].reset_index(drop=True)
        R = Runner(df, split["cv_folds"])
        run_e6(R)
        old = pd.read_csv(RESULTS_DIR / "experiments_cv.csv")
        old_f = pd.read_csv(RESULTS_DIR / "experiments_cv_folds.csv")
        res = pd.concat([old[old["experiment"] != "E6"], pd.DataFrame(R.rows)], ignore_index=True)
        res.to_csv(RESULTS_DIR / "experiments_cv.csv", index=False)
        pd.concat([old_f[old_f["experiment"] != "E6"], pd.DataFrame(R.fold_rows)], ignore_index=True).to_csv(
            RESULTS_DIR / "experiments_cv_folds.csv", index=False)
        plot_experiments(res)
        return 0

    df, split, _ = load_dataset_and_split()
    trval_ids = set(split["train"]) | set(split["val"])
    df = df[df["id"].isin(trval_ids)].reset_index(drop=True)
    R = Runner(df, split["cv_folds"], use_cache=not args.no_cache)
    selected: dict = {}
    print(f"5-fold CV on {len(df)} train+val reviews (test set untouched)\n")

    # B0 ----------------------------------------------------------------------
    base = Config()
    R.run_cfg("B0", "TF-IDF unigram + LogReg (raw text)", base, "canonical baseline from the brief")
    selected["B0"] = base.label()

    # E1 preprocessing --------------------------------------------------------
    e1 = {}
    for preset in PRESETS:
        cfg = Config(preset=preset, features="tfidf_12")
        e1[preset] = R.run_cfg("E1", f"text = {preset}", cfg)
    preset = _best(e1)
    selected["E1_preset"] = preset

    # E2 representation -------------------------------------------------------
    e2 = {}
    for feat, nice in FEATURE_SETS:
        e2[feat] = R.run_cfg("E2", nice, Config(preset=preset, features=feat))
    feats = _best(e2)
    selected["E2_features"] = feats

    # E3 model ----------------------------------------------------------------
    e3 = {}
    models = [("mnb", "Multinomial Naive Bayes"), ("cnb", "Complement Naive Bayes"),
              ("logreg", "Logistic Regression"), ("linsvm", "Linear SVM")]
    if not args.fast:
        models.append(("lightgbm", "LightGBM (gradient boosting)"))
    for m, nice in models:
        e3[m] = R.run_cfg("E3", nice, Config(preset=preset, features=feats, model=m))
    model = _best(e3)
    selected["E3_model"] = model

    # E4 hyper-parameters -----------------------------------------------------
    e4 = {}
    if model in C_GRID:
        for C in C_GRID[model]:
            for cw in (None, "balanced"):
                cfg = Config(preset=preset, features=feats, model=model, C=C, class_weight=cw)
                e4[(C, cw)] = R.run_cfg("E4", f"C={C:g}, class_weight={cw or 'none'}", cfg)
        C, cw = _best(e4)
    else:
        C, cw = 1.0, None
    best = Config(preset=preset, features=feats, model=model, C=C, class_weight=cw)
    selected["E4_C"], selected["E4_class_weight"] = C, cw
    selected["pass1_label"] = best.label()

    # Further coordinate-descent passes ----------------------------------------------------------
    # E1-E4 choose one factor at a time, and the early stages ran while the later factors were still at
    # their defaults (the text preset was picked with word n-grams and C = 1). Factors can interact, so
    # every factor is re-chosen with all others fixed at the current best until a full pass changes nothing.
    # Still cross-validation only; the test set plays no part.
    trace = [{"pass": 1, "config": best.label(), "cv_macro_f1": R.cache[best.key()] and
              round(float(np.mean([f["macro_f1"] for f in R.cache[best.key()]["folds"]])), 4)}]
    for pass_no in (2, 3, 4):
        new = coordinate_pass(R, best, f"P{pass_no}")
        trace.append({"pass": pass_no, "config": new.label(),
                      "cv_macro_f1": round(float(np.mean([f["macro_f1"] for f in R.cache[new.key()]["folds"]])), 4)})
        if new == best:
            break
        best = new
    selected["coordinate_descent"] = trace

    # E5 training data size ---------------------------------------------------
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        cfg = Config(**{**best.__dict__, "train_fraction": frac})
        R.run_cfg("E5", f"{int(frac * 100)}% of training fold", cfg)

    # A: one component of the final configuration changed at a time (all cached by the last pass) -------
    changes = [(f"text = {p}", {"preset": p}) for p in PRESETS]
    changes += [("word 1-2-grams only (no char n-grams)", {"features": "tfidf_12"}),
                ("char 3-5-grams only (no word n-grams)", {"features": "char_35"}),
                ("class weighting " + ("off" if best.class_weight else "balanced"),
                 {"class_weight": None if best.class_weight else "balanced"})]
    for name, change in changes:
        cfg = replace(best, **change)
        if cfg != best:
            R.run_cfg("A", name, cfg, "ablation: final configuration with one component changed")

    run_e6(R)

    selected["final_config"] = best.__dict__
    selected["final_label"] = best.label()

    # Save ---------------------------------------------------------------------
    RESULTS_DIR.mkdir(exist_ok=True)
    res = pd.DataFrame(R.rows)
    res.to_csv(RESULTS_DIR / "experiments_cv.csv", index=False)
    pd.DataFrame(R.fold_rows).to_csv(RESULTS_DIR / "experiments_cv_folds.csv", index=False)
    (RESULTS_DIR / "experiments_selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    plot_experiments(res)
    print("\nSelected configuration:", best.label())
    return 0


E6_C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)


def run_e6(R: "Runner") -> None:
    """E6: frozen IndoBERT sentence embeddings + Logistic Regression (same folds)."""
    full_df, _, _ = load_dataset_and_split()
    row_of = {i: r for r, i in enumerate(full_df["id"])}
    found = False
    for tag, nice in [("indobert_lite", "IndoBERT-lite"), ("indobert_base", "IndoBERT-base")]:
        path = MODELS_DIR / f"{tag}_frozen_emb.npy"
        if not path.exists():
            continue
        found = True
        emb = np.load(path)
        # same tuning budget as the sparse model's E4: C x class weighting (a first 2-value grid had its best
        # cell on the edge, so the grid is log-spaced over two and a half decades)
        for C, cw in itertools.product(E6_C_GRID, (None, "balanced")):
            def fp(tr, va, C=C, cw=cw, emb=emb):
                Xtr = emb[[row_of[i] for i in tr["id"]]]
                Xva = emb[[row_of[i] for i in va["id"]]]
                sc = StandardScaler().fit(Xtr)
                clf = LogisticRegression(C=C, class_weight=cw, max_iter=5000)
                clf.fit(sc.transform(Xtr), tr["emotion"])
                return clf.predict(sc.transform(Xva))
            R.run("E6", f"{nice} frozen mean-pool + LogReg (C={C:g}, cw={cw or 'none'})", fp,
                  "contextual embeddings, encoder weights not updated")
    if not found:
        print("  E6 skipped: run `python src/train_transformer.py --skip-finetune` first")


def plot_experiments(res: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main_rows = res[~res["experiment"].isin(["E5", "A", "E6"]) & ~res["experiment"].str.startswith("P")]
    e6 = res[res["experiment"] == "E6"]
    if len(e6):  # one bar per encoder: its best head setting (all cells are in experiments_cv.csv)
        e6 = e6.assign(enc=e6["condition"].str.split(" frozen").str[0])
        best = e6.loc[e6.groupby("enc", sort=False)["macro_f1_mean"].idxmax()]
        best = best.assign(condition=best["condition"].str.replace(" frozen mean-pool + LogReg ", " frozen + LR ",
                                                                   regex=False)
                           + ", best of " + best["enc"].map(e6["enc"].value_counts()).astype(str)).drop(columns="enc")
        main_rows = pd.concat([main_rows, best])
    final = res[(res["experiment"] == "E5") & res["condition"].str.startswith("100%")]
    if len(final):  # the configuration coordinate descent converged to
        final = final.assign(experiment="FINAL", condition="converged: " + final["config"].iloc[0])
        main_rows = pd.concat([main_rows, final])
    main_rows = main_rows.reset_index(drop=True)
    palette = {"B0": "#6b7280", "E1": "#2a78d6", "E2": "#1f9e89", "E3": "#e08a00", "E4": "#8a5cd6", "E6": "#d6336c",
               "FINAL": "#0b5d3b"}
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(main_rows) + 1.2))
    y = np.arange(len(main_rows))[::-1]
    vals, stds = main_rows["macro_f1_mean"].to_numpy(), main_rows["macro_f1_std"].to_numpy()
    typical = vals[vals > np.median(vals) - 0.12]
    lo = max(0.0, typical.min() - 0.04)                 # a few far-off cells must not squash the scale
    hi = min(1.0, vals.max() + 0.06)
    ax.barh(y, vals, xerr=stds, color=[palette.get(e, "#999") for e in main_rows["experiment"]], height=0.7,
            capsize=2)
    for yy, v, sd in zip(y, vals, stds):
        if v < lo:
            ax.text(lo + 0.002, yy, f"{v:.3f} (off scale)", va="center", fontsize=6.5, color="#374151")
        else:
            ax.text(v + sd + 0.002, yy, f"{v:.3f}", va="center", fontsize=6.5, color="#374151")
    ax.set_yticks(y, [f"{e}  {c}" for e, c in zip(main_rows["experiment"], main_rows["condition"])], fontsize=8)
    ax.set_xlim(lo, hi)
    ax.axvline(main_rows.loc[0, "macro_f1_mean"], color="#6b7280", ls="--", lw=1)
    ax.set_xlabel("5-fold CV Macro-F1 (mean +/- std)")
    ax.set_title("CV Macro-F1 per condition (dashed line = B0)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_experiments.png", dpi=180)
    plt.close(fig)

    abl = res[res["experiment"] == "A"]
    full = res[(res["experiment"] == "E5") & res["condition"].str.startswith("100%")]
    if len(abl) and len(full):
        ref = float(full["macro_f1_mean"].iloc[0])
        delta = abl["macro_f1_mean"].to_numpy() - ref
        fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(abl) + 1.3))
        yy = np.arange(len(abl))[::-1]
        ax.barh(yy, delta, xerr=abl["macro_f1_std"], color=["#d6336c" if d < 0 else "#1f9e89" for d in delta],
                height=0.6, capsize=2)
        ax.set_yticks(yy, abl["condition"], fontsize=8)
        ax.axvline(0, color="#374151", lw=1)
        ax.set_xlabel(f"Change in CV Macro-F1 (final configuration = {ref:.3f})", fontsize=9)
        ax.set_title("Ablation: one component changed at a time", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "fig_ablation.png", dpi=180)
        plt.close(fig)

    lc = res[res["experiment"] == "E5"]
    if len(lc):
        fracs = [int(c.split("%")[0]) for c in lc["condition"]]
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        ax.errorbar(fracs, lc["macro_f1_mean"], yerr=lc["macro_f1_std"], marker="o", color="#2a78d6", capsize=3)
        ax.set_xlabel("% of each training fold used")
        ax.set_ylabel("CV Macro-F1")
        ax.set_title("E5 learning curve (selected configuration)")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "fig_learning_curve.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())

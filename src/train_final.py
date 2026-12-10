"""Final training and the ONE-TIME test-set evaluation of the finalists.

    python src/train_final.py

Run after ``src/experiments.py`` (which picks the configuration by cross-validation) and, optionally,
``src/train_transformer.py`` (IndoBERT runs). The test set is used here and nowhere else.

Finalists
---------
  Majority class          sanity floor (always predicts "happy")
  B0 baseline             raw text, TF-IDF unigrams + Logistic Regression
  Previous system         the old deployed model: word+char TF-IDF, one-vs-rest calibrated LightGBM
                          (``models/baseline.joblib``, trained by ``src/train_baseline.py``)
  Selected (deployed)     the configuration chosen by 5-fold CV in experiments.py
  IndoBERT frozen + LR    contextual embeddings without fine-tuning (if embeddings exist)
  IndoBERT fine-tuned     full fine-tuning on CPU (if ``train_transformer.py`` was run)

For every finalist: Macro-F1 with a 95 % bootstrap CI, accuracy, macro precision/recall, weighted F1,
Macro-F1 on the typo-injected copy of the test set, expected calibration error (ECE), latency and size.
The deployed model is also compared with every other finalist by a paired bootstrap of the Macro-F1
difference and an exact McNemar test.

Outputs (all in results/ unless noted)
--------------------------------------
models/emotion_model.joblib, models/emotion_model_meta.json   the deployed model
final_test_comparison.csv (+ model_comparison.csv copy)       one row per finalist
final_significance.csv                                         deployed vs. each other finalist
per_class_<key>.csv, fig_confusion_<key>.png                   per-class metrics / confusion matrices
fig_reliability.png                                            reliability diagram (calibration)
robustness_curve.csv, fig_robustness_curve.png                 Macro-F1 vs. injected typo rate
slang_perturbation.csv                                         formal -> slang substitution test
predictions_final_test.csv                                     deployed model's test predictions
oof_predictions_trainval.csv                                   out-of-fold predictions (label-noise audit)
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.metrics import precision_score, recall_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibration import TemperatureScaledClassifier  # noqa: E402
from data_loader import EMOTIONS, RESULTS_DIR, SEED, inject_indonesian_typos, load_dataset_and_split  # noqa: E402
from eval_utils import (bootstrap_macro_f1, expected_calibration_error, mcnemar_exact,  # noqa: E402
                        paired_bootstrap_delta, reliability_bins)
from experiments import Config, build_pipeline  # noqa: E402
from preprocess import FALLBACK_SLANG  # noqa: E402

MODELS_DIR = ROOT / "models"
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
N_TYPO_SEEDS = 3  # independent typo draws per noise level (the curve reports mean +/- std)

# formal -> informal forms that are frequent in Indonesian marketplace reviews (used for the slang test)
SLANG_FORMS = {
    "yang": "yg", "tidak": "gak", "sudah": "udh", "banget": "bgt", "dengan": "dgn", "untuk": "utk",
    "karena": "krn", "barang": "brg", "bagus": "bgs", "sama": "sm", "tapi": "tp", "kalau": "klo",
    "jadi": "jd", "lagi": "lg", "saya": "sy", "harga": "hrg", "terima kasih": "makasih",
    "sampai": "sampe", "cepat": "cpt", "belum": "blm", "dari": "dr", "juga": "jg", "bisa": "bs",
}
# Most of the forms above are also in the normaliser's slang dictionary (preprocess.FALLBACK_SLANG), so for
# the deployed model that part of the test mainly checks that normalisation works. The second list uses
# frequent informal spellings that are NOT in the dictionary: a test of what the model has learned itself.
UNSEEN_SLANG_FORMS = {
    "tidak": "gk", "sudah": "dah", "lagi": "lg", "juga": "jg", "bisa": "bs", "cepat": "cepet", "pakai": "pake",
    "saja": "aja", "memang": "emang", "bagaimana": "gimana", "kirim": "krm", "dengan": "dg", "kurang": "krg",
    "sangat": "sgt", "harus": "hrs", "tapi": "tpi", "belum": "blom", "terima kasih": "tq", "penjual": "seller",
}
SLANG_TESTS = {
    "dictionary slang": {f: s for f, s in SLANG_FORMS.items() if s in FALLBACK_SLANG},
    "unseen slang": {f: s for f, s in UNSEEN_SLANG_FORMS.items() if s not in FALLBACK_SLANG},
}


# --------------------------------------------------------------------------- #
# Model wrappers: every finalist exposes predict_proba(list[str]) -> (n, 5) in EMOTIONS order
# --------------------------------------------------------------------------- #
def build_deployed(cfg: Config):
    """The CV-selected pipeline plus a probability layer fitted on out-of-fold scores of the training data.

    Linear models (decision_function) get temperature scaling, which leaves every prediction unchanged and
    only fixes the confidence; anything else without predict_proba would get Platt scaling.
    """
    pipe = build_pipeline(cfg)
    clf = pipe.steps[-1][1]
    if hasattr(clf, "decision_function"):
        pipe.steps[-1] = ("clf", TemperatureScaledClassifier(clf, cv=5, random_state=SEED))
    elif not hasattr(clf, "predict_proba"):
        pipe.steps[-1] = ("clf", CalibratedClassifierCV(clf, method="sigmoid", cv=5))
    return pipe


def _ordered(pipe, probs: np.ndarray) -> np.ndarray:
    classes = list(pipe.classes_) if hasattr(pipe, "classes_") else EMOTIONS
    return probs[:, [classes.index(e) for e in EMOTIONS]]


class SkModel:
    def __init__(self, pipe):
        self.pipe = pipe

    def predict_proba(self, texts):
        return _ordered(self.pipe, self.pipe.predict_proba(list(texts)))


class LegacyModel:
    """Old OVR multi-label LightGBM: independent per-class probabilities (they do not sum to 1)."""

    def __init__(self, path: Path):
        self.pipe = joblib.load(path)

    def predict_proba(self, texts):
        return np.asarray(self.pipe.predict_proba(list(texts)))  # columns already in EMOTIONS order


class FineTunedModel:
    """Fine-tuned IndoBERT on CPU. The robustness and slang tests run it on 18 perturbed copies of the test set
    (minutes on CPU), so every result is cached on disk (keyed by the weights file and the exact texts): if the run is
    interrupted, a rerun skips the copies it has already scored. Small batches and a free-memory check before
    each batch keep it from crashing - or crowding out other programs - on a laptop that is short of memory."""

    def __init__(self, path: Path, threads: int = 8):
        import torch
        from transformers import AutoModelForSequenceClassification, BertTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = BertTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path)).eval()
        id2label = self.model.config.id2label
        self.order = [int(k) for k, _ in sorted(id2label.items(), key=lambda kv: EMOTIONS.index(kv[1]))]
        weights = max(path.glob("*.safetensors"), default=None) or max(path.glob("*.bin"))
        self.weights_id = f"{weights.name}:{weights.stat().st_size}:{int(weights.stat().st_mtime)}"
        self.cache_dir = path.parent / f"{path.name}_pred_cache"
        self.use_cache = True

    def _cache_path(self, texts) -> Path:
        h = hashlib.sha1(self.weights_id.encode("utf-8"))
        for t in texts:
            h.update(t.encode("utf-8") + b"\x00")
        return self.cache_dir / f"{h.hexdigest()[:20]}.npy"

    def predict_proba(self, texts, batch_size: int = 16):
        from train_transformer import oom_retry, wait_for_memory

        texts = list(texts)
        cache = self._cache_path(texts)
        if self.use_cache and cache.exists():
            return np.load(cache)
        probs = np.zeros((len(texts), len(EMOTIONS)))
        order = np.argsort([len(t) for t in texts], kind="stable")  # length-sorted batches pad far less
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                idx = order[i:i + batch_size]
                enc = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=128,
                               return_tensors="pt")
                wait_for_memory(0.4, "IndoBERT inference batch")
                logits = oom_retry(lambda: self.model(**enc).logits)
                probs[idx] = self.torch.softmax(logits, -1).numpy()[:, self.order]
        # Write only when caching is on: with it off (timing passes, or a modified model such as an INT8
        # copy) a write could replace the float32 predictions stored under the same key.
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache, probs)
        return probs


def ms_per_review(model, texts, repeats: int = 7) -> float:
    """CPU inference time per review: median of `repeats` full passes over `texts` after a warm-up pass.
    A single pass is not enough on a shared laptop: the deployed model measured 0.31, 0.11 and 0.54 ms per
    review in three single-pass runs (2026-12-05 and 2026-12-10), depending on what else was running."""
    texts = list(texts)
    model.predict_proba(texts)  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba(texts)
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times)) / len(texts)


# --------------------------------------------------------------------------- #
# Perturbations
# --------------------------------------------------------------------------- #
def typo_texts(texts, level: float, seed: int) -> list[str]:
    random.seed(seed)
    return [inject_indonesian_typos(t, noise_level=level) if level > 0 else t for t in texts]


def slangify(text: str, forms: dict[str, str] = SLANG_FORMS) -> str:
    out = text
    for formal, informal in forms.items():
        out = re.sub(rf"(?i)\b{re.escape(formal)}\b", informal, out)
    return out


# --------------------------------------------------------------------------- #
def metrics_row(name: str, y, probs: np.ndarray, probs_noisy: np.ndarray | None, extra: dict) -> dict:
    pred = np.array(EMOTIONS)[probs.argmax(1)]
    conf = probs.max(1)
    lo, hi = bootstrap_macro_f1(y, pred)
    row = {
        "model": name,
        "macro_f1": round(f1_score(y, pred, average="macro"), 4),
        "macro_f1_ci95": f"[{lo:.3f}, {hi:.3f}]",
        "accuracy": round(accuracy_score(y, pred), 4),
        "macro_precision": round(precision_score(y, pred, average="macro", zero_division=0), 4),
        "macro_recall": round(recall_score(y, pred, average="macro", zero_division=0), 4),
        "weighted_f1": round(f1_score(y, pred, average="weighted"), 4),
        "ece": round(expected_calibration_error(conf, pred == np.asarray(y)), 4),
        "mean_confidence": round(float(conf.mean()), 4),
    }
    if probs_noisy is not None:
        pn = np.array(EMOTIONS)[probs_noisy.argmax(1)]
        row["macro_f1_noisy"] = round(f1_score(y, pn, average="macro"), 4)
        row["robustness_drop"] = round(row["macro_f1"] - row["macro_f1_noisy"], 4)
        row["prediction_flips_noisy"] = round(float((pn != pred).mean()), 4)
    row.update(extra)
    return row


def plot_confusion(y, pred, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y, pred, labels=EMOTIONS)
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            ax.text(j, i, f"{norm[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=7.5,
                    color="white" if norm[i, j] > 0.55 else "#1f2937")
    ax.set_xticks(range(5), EMOTIONS, rotation=30)
    ax.set_yticks(range(5), EMOTIONS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> int:
    t_all = time.time()
    df, split, sub = load_dataset_and_split()
    trval = pd.concat([sub["train"], sub["val"]]).reset_index(drop=True)
    test = sub["test"]
    y = test["emotion"].to_numpy()
    selected = json.loads((RESULTS_DIR / "experiments_selected.json").read_text(encoding="utf-8"))
    cfg = Config(**{k: v for k, v in selected["final_config"].items() if k != "train_fraction"})
    print(f"Selected by CV: {cfg.label()}")
    # The greedy first pass (E1-E4) picked a different configuration before coordinate descent converged;
    # it is evaluated as a separate finalist so the effect of the extended search is visible.
    pass1 = Config(preset=selected["E1_preset"], features=selected["E2_features"], model=selected["E3_model"],
                   C=selected["E4_C"], class_weight=selected["E4_class_weight"])

    finalists: dict[str, dict] = {}  # key -> {name, model (optional), probs, probs_noisy, extra}

    # Majority-class floor ------------------------------------------------------
    maj = trval["emotion"].value_counts().idxmax()
    p = np.tile(np.eye(5)[EMOTIONS.index(maj)], (len(test), 1))
    finalists["majority"] = dict(name=f"Majority class ('{maj}')", probs=p, probs_noisy=p, extra={})

    # Classical models trained on the full 90 % ------------------------------------
    classical = [("b0", "B0 baseline: TF-IDF unigram + LogReg", Config())]
    if pass1 != cfg:
        classical.append(("pass1", f"Greedy pass-1 choice: {pass1.label()}", pass1))
    classical.append(("deployed", f"Selected: {cfg.label()}", cfg))
    for key, name, c in classical:
        t0 = time.time()
        pipe = build_deployed(c) if key in ("deployed", "pass1") else build_pipeline(c)
        pipe.fit(trval["text"].tolist(), trval["emotion"])
        fit_s = time.time() - t0
        m = SkModel(pipe)
        probs = m.predict_proba(test["text"])
        ms = ms_per_review(m, test["text"])
        path = MODELS_DIR / ("emotion_model.joblib" if key == "deployed" else "_tmp_b0.joblib")
        joblib.dump(pipe, path, compress=3)
        size = path.stat().st_size / 1e6
        if key != "deployed":
            path.unlink()
        finalists[key] = dict(name=name, model=m, probs=probs, probs_noisy=m.predict_proba(test["text_noisy"]),
                              extra={"train_seconds": round(fit_s, 1), "ms_per_review_cpu": round(ms, 3),
                                     "model_size_mb": round(size, 1)})

    # Previous deployed system ---------------------------------------------------------
    legacy_path = MODELS_DIR / "baseline.joblib"
    if legacy_path.exists():
        m = LegacyModel(legacy_path)
        probs = m.predict_proba(test["text"])
        ms = ms_per_review(m, test["text"])
        finalists["previous"] = dict(name="Previous system: word+char TF-IDF + calibrated OVR LightGBM", model=m,
                                     probs=probs, probs_noisy=m.predict_proba(test["text_noisy"]),
                                     extra={"ms_per_review_cpu": round(ms, 3),
                                            "model_size_mb": round(legacy_path.stat().st_size / 1e6, 1)})

    # IndoBERT: frozen features + LR, and fine-tuned -----------------------------------
    cv = pd.read_csv(RESULTS_DIR / "experiments_cv.csv")
    row_of = {i: r for r, i in enumerate(df["id"])}
    for tag, nice in [("indobert_lite", "IndoBERT-lite"), ("indobert_base", "IndoBERT-base")]:
        emb_p, emb_np = MODELS_DIR / f"{tag}_frozen_emb.npy", MODELS_DIR / f"{tag}_frozen_emb_noisy.npy"
        rows = cv[(cv["experiment"] == "E6") & cv["condition"].str.startswith(nice)]
        if emb_p.exists() and emb_np.exists() and len(rows):
            best_cond = rows.sort_values("macro_f1_mean").iloc[-1]["condition"]
            best_c = float(re.search(r"C=([\d.]+)", best_cond).group(1))
            cw_m = re.search(r"cw=(\w+)", best_cond)
            best_cw = "balanced" if cw_m and cw_m.group(1) == "balanced" else None
            emb, emb_n = np.load(emb_p), np.load(emb_np)
            Xtr = emb[[row_of[i] for i in trval["id"]]]
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(C=best_c, class_weight=best_cw, max_iter=5000).fit(sc.transform(Xtr),
                                                                                        trval["emotion"])
            te = [row_of[i] for i in test["id"]]
            order = [list(clf.classes_).index(e) for e in EMOTIONS]
            # cost of the frozen model = encoder forward pass (timed while encoding) + encoder files on disk
            flog_p = RESULTS_DIR / f"{tag}_frozen_log.json"
            flog = json.loads(flog_p.read_text(encoding="utf-8")) if flog_p.exists() else {}
            enc_dir = ROOT / "models" / "hf" / {"indobert_base": "indobert-base-p1",
                                                "indobert_lite": "indobert-lite-base-p1"}[tag]
            enc_mb = sum(f.stat().st_size for f in enc_dir.glob("*") if f.is_file()) / 1e6 if enc_dir.exists() else None
            head_mb = (clf.coef_.size + clf.intercept_.size + 2 * sc.mean_.size) * 8 / 1e6
            finalists[f"{tag}_frozen"] = dict(
                name=f"{nice} frozen + LogReg (C={best_c:g}, cw={best_cw or 'none'})",
                probs=clf.predict_proba(sc.transform(emb[te]))[:, order],
                probs_noisy=clf.predict_proba(sc.transform(emb_n[te]))[:, order],
                extra={"train_seconds": flog.get("seconds_total"),
                       "ms_per_review_cpu": flog.get("ms_per_review"),
                       "model_size_mb": round(enc_mb + head_mb, 1) if enc_mb else None})
        pred_p = RESULTS_DIR / f"predictions_{tag}_test.csv"
        log_p = RESULTS_DIR / f"{tag}_training_log.json"
        if pred_p.exists() and log_p.exists():
            pr = pd.read_csv(pred_p).set_index("id").loc[test["id"]]
            log = json.loads(log_p.read_text(encoding="utf-8"))
            ft_dir = MODELS_DIR / f"{tag}_finetuned"
            entry = dict(name=f"{nice} fine-tuned (best epoch {log['best_epoch']}, CPU)",
                         probs=pr[[f"prob_{e}" for e in EMOTIONS]].to_numpy(),
                         probs_noisy=pr[[f"probnoisy_{e}" for e in EMOTIONS]].to_numpy(),
                         extra={"train_seconds": log["train_seconds_total"],
                                "ms_per_review_cpu": log["test_inference_ms_per_review"],
                                "model_size_mb": round(sum(f.stat().st_size for f in ft_dir.glob("*")) / 1e6, 1)
                                if ft_dir.exists() else None,
                                "train_size": log["train_size"]})
            if ft_dir.exists():
                entry["model"] = FineTunedModel(ft_dir)
                # Re-time in this run, under the same conditions as the classical models (cache bypassed).
                entry["model"].use_cache = False
                entry["extra"]["ms_per_review_cpu"] = round(ms_per_review(entry["model"], test["text"], repeats=3), 2)
                entry["model"].use_cache = True
            finalists[f"{tag}_finetuned"] = entry

    # Comparison table -----------------------------------------------------------------
    rows = [metrics_row(f["name"], y, f["probs"], f["probs_noisy"], {"key": k, **f["extra"]})
            for k, f in finalists.items()]
    comp = pd.DataFrame(rows)
    comp.to_csv(RESULTS_DIR / "final_test_comparison.csv", index=False)
    comp.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print("\n" + comp[["model", "macro_f1", "macro_f1_ci95", "accuracy", "macro_f1_noisy", "ece"]].to_string(index=False))

    # Significance: deployed vs. each other finalist ------------------------------------------
    dep_pred = np.array(EMOTIONS)[finalists["deployed"]["probs"].argmax(1)]
    sig = []
    for k, f in finalists.items():
        if k in ("deployed", "majority"):
            continue
        other = np.array(EMOTIONS)[f["probs"].argmax(1)]
        sig.append({"comparison": f"Selected vs. {f['name']}", "key": k,
                    **{f"bootstrap_{a}": round(b, 4) for a, b in paired_bootstrap_delta(y, dep_pred, other).items()},
                    **{f"mcnemar_{a}": (round(b, 4) if isinstance(b, float) else b)
                       for a, b in mcnemar_exact(y, dep_pred, other).items()}})
    pd.DataFrame(sig).to_csv(RESULTS_DIR / "final_significance.csv", index=False)

    # Per-class + confusion matrices -------------------------------------------------------------
    for k, f in finalists.items():
        if k == "majority":
            continue
        pred = np.array(EMOTIONS)[f["probs"].argmax(1)]
        rep = pd.DataFrame(classification_report(y, pred, labels=EMOTIONS, output_dict=True, zero_division=0)).T
        rep.round(4).to_csv(RESULTS_DIR / f"per_class_{k}.csv")
        if k in ("deployed", "b0", "previous", "pass1") or k.endswith("finetuned"):
            plot_confusion(y, pred, f["name"][:60], RESULTS_DIR / f"fig_confusion_{k}.png")

    # Calibration of the deployed model: before vs. after temperature scaling ----------------------------
    dep_clf = finalists["deployed"]["model"].pipe.named_steps["clf"]
    raw_probs, calib = None, {}
    if isinstance(dep_clf, TemperatureScaledClassifier):
        pipe = finalists["deployed"]["model"].pipe
        Xt = pipe[:-1].transform(test["text"].tolist())
        raw_probs = _ordered(pipe, dep_clf.predict_proba_uncalibrated(Xt))
        after = finalists["deployed"]["probs"]
        assert (raw_probs.argmax(1) == after.argmax(1)).all(), "temperature scaling must not change predictions"
        calib = {"temperature": round(dep_clf.temperature_, 4),
                 "fitted_on": "5-fold out-of-fold logits of the 90 % training data (test set not used)",
                 "train_oof_nll_before": round(dep_clf.oof_nll_before_, 4),
                 "train_oof_nll_after": round(dep_clf.oof_nll_after_, 4),
                 "test_accuracy": round(float((dep_pred == y).mean()), 4),
                 "test_mean_confidence_before": round(float(raw_probs.max(1).mean()), 4),
                 "test_mean_confidence_after": round(float(after.max(1).mean()), 4),
                 "ece_before": round(expected_calibration_error(raw_probs.max(1), dep_pred == y), 4),
                 "ece_after": round(expected_calibration_error(after.max(1), dep_pred == y), 4)}
        (RESULTS_DIR / "calibration.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")
        print(f"Temperature scaling: T={calib['temperature']}, ECE {calib['ece_before']} -> {calib['ece_after']}")

    # Reliability diagram ---------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], ls="--", color="#9ca3af", lw=1, label="perfect calibration")
    colors = {"deployed": "#2a78d6", "previous": "#e08a00", "b0": "#6b7280", "pass1": "#d6336c"}
    short = {"deployed": "Deployed (raw, word+char, LR C=1)", "previous": "Previous system (OVR LightGBM)",
             "b0": "B0 baseline (unigrams + LR)", "pass1": "Greedy pass-1 (cleaned, LR C=0.3)"}

    def legend_name(k: str, f: dict) -> str:
        if k in short:
            return short[k]
        if k.endswith("_finetuned"):
            return "IndoBERT fine-tuned (CPU)"
        if k.endswith("_frozen"):
            return "IndoBERT frozen + LR"
        return f["name"][:34]
    if raw_probs is not None:
        bins = reliability_bins(raw_probs.max(1), dep_pred == y)
        ax.plot([b[2] for b in bins], [b[1] for b in bins], marker="o", ms=3.5, ls=":", color="#2a78d6",
                alpha=0.6, label=f"Deployed, before temperature scaling, ECE={calib['ece_before']:.3f}")
    for k, f in finalists.items():
        if k not in colors and not k.endswith("finetuned"):
            continue
        pred = np.array(EMOTIONS)[f["probs"].argmax(1)]
        bins = reliability_bins(f["probs"].max(1), pred == y)
        ece = expected_calibration_error(f["probs"].max(1), pred == y)
        ax.plot([b[2] for b in bins], [b[1] for b in bins], marker="o", ms=3.5,
                color=colors.get(k, "#7c3aed"), label=f"{legend_name(k, f)}, ECE={ece:.3f}")
    ax.set_xlabel("Mean predicted confidence (bin)")
    ax.set_ylabel("Observed accuracy (bin)")
    ax.set_title("Reliability diagram (test set)", fontsize=10)
    ax.legend(fontsize=6.5, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_reliability.png", dpi=180)
    plt.close(fig)

    # Robustness curve + slang test (models we can re-run) ---------------------------------------------
    runnable = {k: f for k, f in finalists.items() if "model" in f}
    curve = []
    for level in NOISE_LEVELS:
        seeds = [0] if level == 0 else list(range(N_TYPO_SEEDS))
        variants = [typo_texts(test["text"].tolist(), level, seed=SEED + int(level * 100) + 1000 * s) for s in seeds]
        for k, f in runnable.items():
            f1s = [f1_score(y, np.array(EMOTIONS)[f["model"].predict_proba(t).argmax(1)], average="macro")
                   for t in variants]
            curve.append({"key": k, "model": f["name"], "typo_rate": level, "macro_f1": round(float(np.mean(f1s)), 4),
                          "macro_f1_std": round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0,
                          "typo_draws": len(f1s)})
    curve = pd.DataFrame(curve)
    curve.to_csv(RESULTS_DIR / "robustness_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for k, g in curve.groupby("key", sort=False):
        c = colors.get(k, "#7c3aed")
        ax.plot(g["typo_rate"] * 100, g["macro_f1"], marker="o", ms=3.5, label=legend_name(k, runnable[k]), color=c)
        ax.fill_between(g["typo_rate"] * 100, g["macro_f1"] - g["macro_f1_std"], g["macro_f1"] + g["macro_f1_std"],
                        color=c, alpha=0.15, lw=0)
    ax.set_xlabel("% of words with an injected typo")
    ax.set_ylabel("Test Macro-F1")
    ax.set_title(f"Robustness to spelling noise (mean +/- std of {N_TYPO_SEEDS} typo draws)", fontsize=9)
    ax.legend(fontsize=6.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_robustness_curve.png", dpi=180)
    plt.close(fig)

    slang_rows = []
    for test_name, forms in SLANG_TESTS.items():
        slang_texts = [slangify(t, forms) for t in test["text"]]
        changed = np.array([a != b for a, b in zip(slang_texts, test["text"])])
        for k, f in runnable.items():
            base = np.array(EMOTIONS)[f["probs"].argmax(1)]
            sl = np.array(EMOTIONS)[f["model"].predict_proba(slang_texts).argmax(1)]
            slang_rows.append({"test": test_name, "substitutions": len(forms), "key": k, "model": f["name"],
                               "reviews_changed": int(changed.sum()),
                               "macro_f1_original": round(f1_score(y, base, average="macro"), 4),
                               "macro_f1_slangified": round(f1_score(y, sl, average="macro"), 4),
                               "prediction_flip_rate_on_changed": round(float((base != sl)[changed].mean()), 4)})
    pd.DataFrame(slang_rows).to_csv(RESULTS_DIR / "slang_perturbation.csv", index=False)

    # The fine-tuned transformer is not needed any more: free its ~1 GB before the out-of-fold refits below
    # (on 2026-12-10 those refits ran out of memory while it was still loaded).
    import gc
    for f in finalists.values():
        if isinstance(f.get("model"), FineTunedModel):
            del f["model"]
    gc.collect()

    # Deployed model's predictions (for error analysis) -----------------------------------------------------
    dp = finalists["deployed"]["probs"]
    out = pd.DataFrame({"id": test["id"], "text": test["text"], "true": y, "pred": dep_pred,
                        "confidence": dp.max(1).round(4),
                        "margin": np.round(np.sort(dp, 1)[:, -1] - np.sort(dp, 1)[:, -2], 4),
                        "second": np.array(EMOTIONS)[np.argsort(dp, 1)[:, -2]]})
    for j, e in enumerate(EMOTIONS):
        out[f"prob_{e}"] = dp[:, j].round(4)
    out.to_csv(RESULTS_DIR / "predictions_final_test.csv", index=False)

    # Out-of-fold predictions on train+val (for the label-noise audit) ------------------------------------
    oof = []
    for k, fold in enumerate(split["cv_folds"]):
        tr, va = df[df["id"].isin(fold["train"])], df[df["id"].isin(fold["val"])]
        pipe = build_deployed(cfg).fit(tr["text"].tolist(), tr["emotion"])
        pr = SkModel(pipe).predict_proba(va["text"])
        o = pd.DataFrame({"id": va["id"].values, "text": va["text"].values, "true": va["emotion"].values,
                          "pred": np.array(EMOTIONS)[pr.argmax(1)], "confidence": pr.max(1).round(4),
                          "prob_true": pr[np.arange(len(va)), [EMOTIONS.index(t) for t in va["emotion"]]].round(4),
                          "fold": k})
        oof.append(o)
    pd.concat(oof).to_csv(RESULTS_DIR / "oof_predictions_trainval.csv", index=False)

    # Metadata of the deployed model ---------------------------------------------------------------------
    dep_row = comp[comp["key"] == "deployed"].iloc[0].to_dict()
    cv_row = cv[cv["config"] == cfg.label()].sort_values("macro_f1_mean").iloc[-1]
    meta = {
        "labels": EMOTIONS,
        "config": cfg.__dict__,
        "config_label": cfg.label(),
        "probability_layer": (f"temperature scaling, T={calib['temperature']:.3f} (fitted on 5-fold out-of-fold "
                              "logits of the training data; predictions unchanged)") if calib
        else "native (predict_proba)" if hasattr(build_pipeline(cfg).steps[-1][1], "predict_proba")
        else "Platt scaling (CalibratedClassifierCV, sigmoid, cv=5)",
        "calibration": calib,
        "trained_on": f"train+val, {len(trval)} reviews",
        "cv_macro_f1_mean": float(cv_row["macro_f1_mean"]),
        "cv_macro_f1_std": float(cv_row["macro_f1_std"]),
        "test": {k: dep_row[k] for k in ("macro_f1", "macro_f1_ci95", "accuracy", "macro_f1_noisy", "ece",
                                          "ms_per_review_cpu", "model_size_mb")},
        "seed": SEED,
        "created": date.today().isoformat(),
    }
    (MODELS_DIR / "emotion_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved models/emotion_model.joblib  ({meta['config_label']})")
    print(f"Done in {time.time() - t_all:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

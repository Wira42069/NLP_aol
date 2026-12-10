"""Two follow-ups on the fine-tuned IndoBERT (report section 7.2), without any retraining.

1. Temperature scaling. The deployed linear model's probabilities are temperature-scaled; IndoBERT's were
   not, so the ECE comparison (0.064 vs 0.096) was not like for like. Here a single temperature is fitted
   on IndoBERT's *validation* predictions (the 945 reviews it used for epoch selection; never the test
   set) and the test ECE / NLL are reported before and after. Scaling does not change any prediction.
   Softmax probabilities are used as log-probabilities, which equal the logits up to a per-row constant,
   so softmax(log p / T) = softmax(logits / T).

2. INT8 dynamic quantisation (``torch.quantization.quantize_dynamic`` on the nn.Linear layers), the
   standard CPU speed-up for BERT models: file size, CPU time per review and test Macro-F1 compared with
   the float32 model in the same session.

Output: results/indobert_extras.json.     python src/indobert_extras.py
Needs ~2 GB of free memory; it waits for memory before each inference batch (train_transformer.wait_for_memory).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibration import fit_temperature  # noqa: E402
from data_loader import EMOTIONS, RESULTS_DIR, load_dataset_and_split  # noqa: E402
from eval_utils import bootstrap_macro_f1, expected_calibration_error  # noqa: E402
from train_final import FineTunedModel  # noqa: E402

MODEL_DIR = ROOT / "models" / "indobert_base_finetuned"
TIMING_REVIEWS = 200
TIMING_REPEATS = 3


def nll(probs: np.ndarray, y_idx: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-12, None)).mean())


def ece(probs: np.ndarray, y_idx: np.ndarray) -> float:
    return expected_calibration_error(probs.max(1), probs.argmax(1) == y_idx)


def time_per_review(model: FineTunedModel, texts: list[str]) -> float:
    model.use_cache = False
    model.predict_proba(texts[:32])  # warm-up
    times = []
    for _ in range(TIMING_REPEATS):
        t0 = time.perf_counter()
        model.predict_proba(texts)
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times)) / len(texts)


def state_dict_mb(model) -> float:
    import torch
    fd, path = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    try:
        torch.save(model.state_dict(), path)
        return round(os.path.getsize(path) / 1e6, 1)
    finally:
        os.remove(path)


def main() -> int:
    import torch

    _, _, sub = load_dataset_and_split()
    val, test = sub["val"], sub["test"]
    yv = np.array([EMOTIONS.index(e) for e in val["emotion"]])
    yt = np.array([EMOTIONS.index(e) for e in test["emotion"]])
    test_texts = test["text"].astype(str).tolist()

    fp32 = FineTunedModel(MODEL_DIR)
    pv = fp32.predict_proba(val["text"].astype(str).tolist())
    pt = fp32.predict_proba(test_texts)
    print(f"val Macro-F1 {f1_score(yv, pv.argmax(1), average='macro'):.4f} (training log: 0.6461) | "
          f"test Macro-F1 {f1_score(yt, pt.argmax(1), average='macro'):.4f} (reported: 0.6671)", flush=True)

    T = fit_temperature(np.log(np.clip(pv, 1e-12, None)), yv)
    scale = lambda p: softmax(np.log(np.clip(p, 1e-12, None)) / T, axis=1)  # noqa: E731
    pt_s, pv_s = scale(pt), scale(pv)
    assert (pt_s.argmax(1) == pt.argmax(1)).all()
    calib = {
        "fitted_on": f"validation split ({len(val)} reviews, the split used for epoch selection)",
        "temperature": round(T, 4),
        "val_nll_before": round(nll(pv, yv), 4), "val_nll_after": round(nll(pv_s, yv), 4),
        "test_ece_before": round(ece(pt, yt), 4), "test_ece_after": round(ece(pt_s, yt), 4),
        "test_nll_before": round(nll(pt, yt), 4), "test_nll_after": round(nll(pt_s, yt), 4),
        "test_mean_confidence_before": round(float(pt.max(1).mean()), 4),
        "test_mean_confidence_after": round(float(pt_s.max(1).mean()), 4),
        "test_accuracy": round(float((pt.argmax(1) == yt).mean()), 4),
        "deployed_model_test_ece": json.loads((ROOT / "models" / "emotion_model_meta.json").read_text())["test"]["ece"],
    }
    print("temperature scaling:", calib, flush=True)
    out_path = RESULTS_DIR / "indobert_extras.json"
    out = {"temperature_scaling": calib,
           "note": "No retraining; the test set was only scored, nothing was tuned on it."}
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")  # saved before the memory-hungry part

    # INT8 dynamic quantisation ------------------------------------------------------------------
    # Quantise the same model object after timing it, so only one copy is ever in memory (a second copy
    # ran the laptop out of memory).
    import gc

    from train_transformer import wait_for_memory

    timing_texts = test_texts[:TIMING_REVIEWS]
    ms_fp32 = time_per_review(fp32, timing_texts)
    mb_fp32 = state_dict_mb(fp32.model)
    gc.collect()
    wait_for_memory(1.0, "INT8 quantisation")
    q = fp32
    q.model = torch.quantization.quantize_dynamic(q.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    q.use_cache = False                       # never read or write the float32 prediction cache
    q.weights_id += ":int8-dynamic"           # and a different cache key, in case caching is ever re-enabled
    gc.collect()
    pq = q.predict_proba(test_texts)
    ms_q = time_per_review(q, timing_texts)
    mb_q = state_dict_mb(q.model)
    f1_fp32 = f1_score(yt, pt.argmax(1), average="macro")
    f1_q = f1_score(yt, pq.argmax(1), average="macro")
    lo, hi = bootstrap_macro_f1(yt, pq.argmax(1))
    quant = {
        "method": "torch.quantization.quantize_dynamic, nn.Linear -> qint8 (CPU)",
        "timing": f"median of {TIMING_REPEATS} passes over {TIMING_REVIEWS} test reviews, same session, batch 16",
        "fp32": {"test_macro_f1": round(f1_fp32, 4), "test_accuracy": round(accuracy_score(yt, pt.argmax(1)), 4),
                 "ms_per_review_cpu": round(ms_fp32, 1), "state_dict_mb": mb_fp32},
        "int8": {"test_macro_f1": round(f1_q, 4), "test_macro_f1_ci95": [round(lo, 4), round(hi, 4)],
                 "test_accuracy": round(accuracy_score(yt, pq.argmax(1)), 4),
                 "ms_per_review_cpu": round(ms_q, 1), "state_dict_mb": mb_q,
                 "test_ece": round(ece(pq, yt), 4)},
        "prediction_agreement_int8_vs_fp32": round(float((pq.argmax(1) == pt.argmax(1)).mean()), 4),
        "speedup": round(ms_fp32 / ms_q, 2),
        "size_reduction": round(mb_fp32 / mb_q, 2),
    }
    print("quantisation:", json.dumps(quant, indent=1), flush=True)
    out["int8_quantisation"] = quant
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

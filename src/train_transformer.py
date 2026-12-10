"""Transformer experiments on CPU: IndoBERT frozen features (E6) and IndoBERT fine-tuning (E7).

    python src/train_transformer.py                 # both stages
    python src/train_transformer.py --skip-finetune # only extract frozen sentence embeddings
    python src/train_transformer.py --skip-frozen --freeze-layers 6   # partial fine-tuning (less memory)

Models (Wilie et al., 2020, IndoNLU), both pre-trained on the Indo4B corpus (~4B words of Indonesian news,
social media, blogs and web text):
  * ``indobenchmark/indobert-base-p1``      BERT-base, 12 layers, 768-d, ~124M parameters,
                                            masked-language-modelling (MLM) + next-sentence-prediction objective
  * ``indobenchmark/indobert-lite-base-p1`` ALBERT-base, 12 layers sharing ONE set of weights, factorised
                                            128-d embeddings, ~11.7M parameters, MLM + sentence-order prediction

Stage 1 (frozen features, E6)
    Encode every review once with the pre-trained encoder (no gradient), mean-pool the last hidden layer
    over real tokens and save the 768-d vectors. ``src/experiments.py`` then trains a Logistic Regression
    on top of them under the same 5-fold CV as every other condition, so the comparison is fair.

Stage 2 (fine-tuning, E7)
    Add a linear classification head on the [CLS] token and fine-tune the network (all encoder layers, or
    only the upper ones with --freeze-layers; the word-embedding matrix is frozen by default) on the fold-0
    training portion of the split; the epoch with the best validation Macro-F1 is kept and then scored
    on the clean and the typo-injected test set. Five-fold fine-tuning is skipped on purpose: on a CPU it
    would take hours, which is itself a finding for the computational-cost discussion.

Outputs
-------
(<tag> = indobert_base | indobert_lite, chosen with --model)
models/<tag>_frozen_emb.npy              (n_reviews x 768) embeddings, row order = dataset.csv
models/<tag>_frozen_emb_noisy.npy        embeddings of ``text_noisy`` (only test rows differ)
models/<tag>_finetuned/                  fine-tuned weights + tokenizer (git-ignored)
results/predictions_<tag>_test.csv       test predictions + probabilities (clean and noisy)
results/<tag>_training_log.json          per-epoch loss / val Macro-F1 / timing / hyper-parameters
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import EMOTIONS, RESULTS_DIR, SEED, load_dataset_and_split  # noqa: E402

MODELS_DIR = ROOT / "models"
MODEL_NAME = "indobenchmark/indobert-base-p1"
# Local copies (downloaded with parallel range requests because the hub download was very slow here)
LOCAL_MODELS = {"indobert_base": MODELS_DIR / "hf" / "indobert-base-p1",
                "indobert_lite": MODELS_DIR / "hf" / "indobert-lite-base-p1"}
HUB_IDS = {"indobert_base": "indobenchmark/indobert-base-p1", "indobert_lite": "indobenchmark/indobert-lite-base-p1"}
MAX_LEN = 128
RESUME_EVERY = 40  # training steps between crash-safe resume points (~2.5 min on this CPU)
LABEL2ID = {e: i for i, e in enumerate(EMOTIONS)}


def peak_memory_gb() -> float | None:
    """Peak private memory (commit) of this process in GB - the quantity that ran out on the laptop."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                   "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                   "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return round(pmc.PeakPagefileUsage / 1e9, 2)
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)  # Linux: KB
    except Exception:  # pragma: no cover - diagnostics only
        return None


def available_memory_gb() -> float | None:
    """Memory the system can still commit (Windows: commit limit - commit charge; elsewhere: free RAM)."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                       "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                       "ullAvailExtendedVirtual")]
            ms = MS()
            ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return ms.ullAvailPageFile / 1e9
        import os
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    except Exception:  # pragma: no cover
        return None


def wait_for_memory(need_gb: float, what: str, max_wait_s: int = 3 * 3600) -> None:
    """Block until `need_gb` can be committed. On a shared laptop this keeps a long CPU run from crashing - or
    from pushing another program out of memory - when something else is using RAM at the same time."""
    t0, last = time.time(), 0.0
    while (avail := available_memory_gb()) is not None and avail < need_gb:
        if time.time() - t0 > max_wait_s:
            raise SystemExit(f"gave up waiting for {need_gb} GB of free memory ({what})")
        if time.time() - last > 300:
            print(f"  waiting for memory before {what}: {avail:.2f} GB free, need {need_gb} GB", flush=True)
            last = time.time()
        time.sleep(20)


def oom_retry(fn, *args, retries: int = 30, wait_s: int = 30, **kwargs):
    """Call fn; if the CPU allocator runs out of memory, free what we can, wait and try again."""
    import gc

    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except RuntimeError as e:
            if "not enough memory" not in str(e) and "out of memory" not in str(e).lower():
                raise
            gc.collect()
            print(f"  out of memory (attempt {attempt + 1}/{retries}) - waiting {wait_s}s, "
                  f"{available_memory_gb() or 0:.2f} GB free", flush=True)
            time.sleep(wait_s)
    raise RuntimeError("still out of memory after retries")


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _batches(texts: list[str], tokenizer, batch_size: int):
    """Length-sorted batches: (original indices, encoding). Sorting by length means each batch is padded
    only to the length of its own longest review; on this CPU it cut inference time several-fold."""
    order = np.argsort([len(t) for t in texts], kind="stable")
    for i in range(0, len(texts), batch_size):
        idx = order[i : i + batch_size]
        chunk = [texts[j] for j in idx]
        yield idx, tokenizer(chunk, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")


def bucket_batches(lengths: np.ndarray, batch_size: int, seed: int) -> list[np.ndarray]:
    """Training batches of similar length (shuffle -> sort inside chunks of 50 batches -> shuffle batches)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(lengths))
    span = batch_size * 50
    batches = []
    for i in range(0, len(idx), span):
        chunk = idx[i : i + span]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[j : j + batch_size] for j in range(0, len(chunk), batch_size)]
    order = rng.permutation(len(batches))
    return [batches[k] for k in order]


# --------------------------------------------------------------------------- #
# Stage 1 - frozen mean-pooled embeddings
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _mean_pool(model, enc) -> np.ndarray:
    hidden = model(**enc).last_hidden_state                      # (B, T, 768)
    mask = enc["attention_mask"].unsqueeze(-1).float()            # ignore [PAD]
    return ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)).numpy()  # mean pooling


def encode_frozen(texts: list[str], tokenizer, model, batch_size: int = 32, checkpoint: Path | None = None) -> np.ndarray:
    """Mean-pooled last-layer vectors. With `checkpoint`, progress is saved every 20 batches and resumed."""
    model.eval()
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    done_mask = np.zeros(len(texts), dtype=bool)
    if checkpoint is not None and checkpoint.exists():
        z = np.load(checkpoint)
        if z["out"].shape == out.shape:
            out, done_mask = z["out"], z["done"]
            print(f"  [frozen] resuming: {int(done_mask.sum())}/{len(texts)} already encoded", flush=True)
    t0 = time.time()
    for b, (idx, enc) in enumerate(_batches(texts, tokenizer, batch_size), 1):
        if done_mask[idx].all():
            continue
        out[idx] = oom_retry(_mean_pool, model, enc)
        done_mask[idx] = True
        if b % 20 == 0:
            print(f"  [frozen] {int(done_mask.sum())}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
            if checkpoint is not None:
                np.savez(checkpoint, out=out, done=done_mask)
    return out


def _source(tag: str) -> str:
    local = LOCAL_MODELS[tag]
    return str(local) if (local / "pytorch_model.bin").exists() else HUB_IDS[tag]


def _tokenizer(tag: str):
    from transformers import BertTokenizer  # both IndoBERT variants ship a WordPiece vocab.txt

    return BertTokenizer.from_pretrained(_source(tag))


def stage_frozen(df: pd.DataFrame, tag: str) -> None:
    from transformers import AutoModel

    wait_for_memory(1.5, "loading the encoder")
    t0 = time.time()
    tok = _tokenizer(tag)
    enc_model = AutoModel.from_pretrained(_source(tag))
    ckpt = MODELS_DIR / f"{tag}_frozen_emb.partial.npz"
    emb = encode_frozen(df["text"].astype(str).tolist(), tok, enc_model, checkpoint=ckpt)
    np.save(MODELS_DIR / f"{tag}_frozen_emb.npy", emb)
    ckpt.unlink(missing_ok=True)
    # only test rows have a different noisy text - re-encode just those
    diff = np.flatnonzero((df["text"] != df["text_noisy"]).to_numpy())
    noisy = emb.copy()
    noisy[diff] = encode_frozen(df["text_noisy"].iloc[diff].astype(str).tolist(), tok, enc_model)
    np.save(MODELS_DIR / f"{tag}_frozen_emb_noisy.npy", noisy)
    seconds = time.time() - t0
    print(f"[frozen] encoded {len(df)} + {len(diff)} noisy reviews in {seconds:.1f}s -> {emb.shape}", flush=True)
    (RESULTS_DIR / f"{tag}_frozen_log.json").write_text(json.dumps({
        "model": HUB_IDS[tag], "reviews_encoded": int(len(df) + len(diff)), "embedding_dim": int(emb.shape[1]),
        "pooling": "mean over non-padding tokens of the last hidden layer", "max_len": MAX_LEN,
        "seconds_total": round(seconds, 1), "ms_per_review": round(1000 * seconds / (len(df) + len(diff)), 1),
        "torch_threads": torch.get_num_threads(), "peak_memory_gb": peak_memory_gb()}, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Stage 2 - full fine-tuning
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_probs(texts: list[str], tokenizer, model, batch_size: int = 32) -> np.ndarray:
    model.eval()
    probs = np.zeros((len(texts), len(EMOTIONS)), dtype=np.float32)
    for idx, enc in _batches(texts, tokenizer, batch_size):
        probs[idx] = oom_retry(lambda e: torch.softmax(model(**e).logits, dim=-1).numpy(), enc)
    return probs


def stage_finetune(sub: dict[str, pd.DataFrame], tag: str, epochs: int, lr: float, batch_size: int,
                   freeze_embeddings: bool = True, freeze_layers: int = 0, grad_checkpointing: bool = False) -> None:
    from transformers import AutoModelForSequenceClassification

    train, val, test = sub["train"], sub["val"], sub["test"]
    wait_for_memory(2.0, "fine-tuning")
    tok = _tokenizer(tag)
    model = AutoModelForSequenceClassification.from_pretrained(
        _source(tag), num_labels=len(EMOTIONS),
        id2label={i: e for e, i in LABEL2ID.items()}, label2id=LABEL2ID,
    )
    if freeze_embeddings:
        # The 50k x 768 word-embedding matrix is ~30 % of IndoBERT-base's parameters. Freezing it saves
        # ~450 MB of gradients + Adam state (this laptop ran out of memory otherwise) and is a common
        # choice for small datasets: the pre-trained token vectors are kept, all 12 encoder layers train.
        model.base_model.embeddings.word_embeddings.weight.requires_grad_(False)
    if freeze_layers:
        # Partial fine-tuning: keep the whole embedding block and the lowest `freeze_layers` encoder layers
        # fixed and train only the upper layers + classifier. Lower layers hold the more general lexical /
        # syntactic features; freezing them removes their gradients, Adam state and stored activations,
        # which is what made fine-tuning fit into the memory this laptop had free.
        if not hasattr(model.base_model.encoder, "layer"):
            raise SystemExit("--freeze-layers is implemented for BERT-style encoders only")
        for p in model.base_model.embeddings.parameters():
            p.requires_grad_(False)
        for layer in model.base_model.encoder.layer[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad_(False)
    if grad_checkpointing:
        # Keep only each layer's input during the forward pass and recompute the rest in the backward pass:
        # a 16 x 128-token batch otherwise stores ~140 MB of activations per trained layer.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if freeze_layers:
            # Transformers makes the embedding output require a gradient when checkpointing is switched on; with
            # frozen lower layers that would back-propagate through them for nothing. Non-reentrant
            # checkpointing does not need it, so switch it off again.
            model.disable_input_require_grads()

    x_tr = train["text"].astype(str).tolist()
    y_tr = torch.tensor(train["emotion"].map(LABEL2ID).to_numpy())
    lengths = np.array([len(t) for t in x_tr])
    steps_per_epoch = math.ceil(len(x_tr) / batch_size)

    no_decay = ("bias", "LayerNorm.weight")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [
        {"params": [p for n, p in trainable if not any(k in n for k in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in trainable if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(params, lr=lr, foreach=False)  # foreach=False avoids large temporary buffers
    total_steps = epochs * steps_per_epoch
    warmup = int(0.1 * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: (s + 1) / max(1, warmup) if s < warmup else max(0.0, (total_steps - s) / max(1, total_steps - warmup))
    )

    n_params = sum(p.numel() for p in model.parameters())
    log = {"model": HUB_IDS[tag], "parameters": n_params,
           "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "frozen_word_embeddings": freeze_embeddings or bool(freeze_layers),
           "frozen_encoder_layers": f"{freeze_layers} of {model.config.num_hidden_layers}",
           "gradient_checkpointing": grad_checkpointing, "max_len": MAX_LEN, "epochs": epochs, "lr": lr,
           "batch_size": batch_size, "weight_decay": 0.01, "warmup_ratio": 0.1, "train_size": len(x_tr),
           "val_size": len(val), "device": "cpu", "torch_threads": torch.get_num_threads(),
           "batching": "length-bucketed", "selection": "best validation Macro-F1 over epochs", "history": []}
    save_dir = MODELS_DIR / f"{tag}_finetuned"
    best_f1 = -1.0
    t_start = time.time()

    # Crash-safe resume. On a shared 16 GB laptop a native allocation can fail inside the backward pass and
    # kill the process (a Windows access violation, which no `except` can catch). Every RESUME_EVERY steps and
    # at the end of each epoch the trainable weights, optimiser, scheduler, RNG and progress are written to
    # disk; a restarted run continues from there. Batches are a fixed function of (seed, epoch), so a resumed
    # run follows the same path as an uninterrupted one.
    resume_p = MODELS_DIR / f"{tag}_finetune_resume.pt"
    run_cfg = {"lr": lr, "epochs": epochs, "batch_size": batch_size, "freeze_layers": freeze_layers,
               "grad_checkpointing": grad_checkpointing, "train_size": len(x_tr)}
    start_epoch, start_step, prev_elapsed, restarts, prev_peak = 1, 0, 0.0, 0, 0.0
    resumed_running, resumed_seen, resumed_epoch_elapsed = 0.0, 0, 0.0
    if resume_p.exists():
        st = torch.load(resume_p, weights_only=False)
        if st["cfg"] == run_cfg:
            missing = model.load_state_dict(st["trainable"], strict=False)
            assert not missing.unexpected_keys, missing.unexpected_keys
            optim.load_state_dict(st["optim"])
            sched.load_state_dict(st["sched"])
            torch.set_rng_state(st["rng"])
            log["history"], best_f1 = st["history"], st["best_f1"]
            start_epoch, start_step = st["epoch"], st["step"]
            resumed_running, resumed_seen, resumed_epoch_elapsed = st["running"], st["n_seen"], st["epoch_elapsed"]
            prev_elapsed, restarts, prev_peak = st["elapsed"], st["restarts"] + 1, st["peak_memory_gb"] or 0.0
            print(f"  [finetune] resumed at epoch {start_epoch} step {start_step} (restart {restarts})", flush=True)
        else:
            print("  [finetune] resume file is for another configuration - starting from scratch", flush=True)
    t_start -= prev_elapsed

    def save_resume(epoch_: int, step_: int, running_: float, n_seen_: int, epoch_elapsed_: float) -> None:
        state = {"cfg": run_cfg, "epoch": epoch_, "step": step_, "running": running_, "n_seen": n_seen_,
                 "epoch_elapsed": epoch_elapsed_, "elapsed": time.time() - t_start, "restarts": restarts,
                 "peak_memory_gb": max(prev_peak, peak_memory_gb() or 0.0), "history": log["history"],
                 "best_f1": best_f1, "rng": torch.get_rng_state(), "optim": optim.state_dict(),
                 "sched": sched.state_dict(),
                 "trainable": {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}}
        tmp = resume_p.with_suffix(".tmp")
        torch.save(state, tmp)
        for attempt in range(30):  # atomic swap: a crash while saving leaves the previous resume point intact
            try:
                os.replace(tmp, resume_p)
                return
            except PermissionError:  # Windows: a virus scanner / indexer briefly holds the old file open
                if attempt == 29:
                    raise
                time.sleep(2)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        t0, running, n_seen = time.time(), 0.0, 0
        if epoch == start_epoch and start_step:
            t0, running, n_seen = time.time() - resumed_epoch_elapsed, resumed_running, resumed_seen
        batches = bucket_batches(lengths, batch_size, SEED + epoch)
        for step, idx in enumerate(batches, 1):
            if epoch == start_epoch and step <= start_step:
                continue  # already trained before the restart
            if (avail := available_memory_gb()) is not None and avail < 0.6:
                wait_for_memory(0.9, "the next training step", max_wait_s=3600)  # let a spike elsewhere pass
            enc = tok([x_tr[i] for i in idx], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            labels = y_tr[torch.as_tensor(idx)]

            def forward_backward():
                optim.zero_grad(set_to_none=True)  # a retried step must not keep half-accumulated gradients
                out = model(**enc, labels=labels)
                out.loss.backward()
                return out.loss.item()

            loss = oom_retry(forward_backward)
            if epoch == 1 and step == 1:  # frozen layers + checkpointing must not cut the gradient path
                no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
                assert not no_grad, f"trainable tensors without a gradient: {no_grad[:5]}"
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            oom_retry(optim.step)
            sched.step()
            running += loss * len(idx); n_seen += len(idx)
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(batches)} loss {running / n_seen:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if step % RESUME_EVERY == 0 and step < len(batches):
                save_resume(epoch, step, running, n_seen, time.time() - t0)
        val_probs = predict_probs(val["text"].astype(str).tolist(), tok, model)
        val_pred = [EMOTIONS[i] for i in val_probs.argmax(1)]
        val_f1 = f1_score(val["emotion"], val_pred, average="macro")
        val_acc = accuracy_score(val["emotion"], val_pred)
        log["history"].append({"epoch": epoch, "train_loss": round(running / n_seen, 4),
                               "val_macro_f1": round(val_f1, 4), "val_accuracy": round(val_acc, 4),
                               "epoch_seconds": round(time.time() - t0, 1)})
        print(f"[finetune] epoch {epoch}: loss {running / n_seen:.4f} | val Macro-F1 {val_f1:.4f} | "
              f"acc {val_acc:.4f} | {time.time() - t0:.0f}s", flush=True)
        if val_f1 > best_f1:  # keep the best epoch on disk instead of a second 500 MB copy in RAM
            best_f1 = val_f1
            model.save_pretrained(save_dir)
            tok.save_pretrained(save_dir)
        (RESULTS_DIR / f"{tag}_training_log.partial.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
        save_resume(epoch + 1, 0, 0.0, 0, 0.0)

    import gc

    del optim, sched, params, trainable, model  # free the training copy before loading the best epoch
    gc.collect()
    model = AutoModelForSequenceClassification.from_pretrained(str(save_dir))
    log["best_epoch"] = max(log["history"], key=lambda h: h["val_macro_f1"])["epoch"]
    log["train_seconds_total"] = round(time.time() - t_start, 1)  # compute time; work lost to crashes excluded
    log["restarts_after_crash"] = restarts
    log["peak_memory_gb"] = max(prev_peak, peak_memory_gb() or 0.0)

    t0 = time.time()
    clean = predict_probs(test["text"].astype(str).tolist(), tok, model)
    log["test_inference_ms_per_review"] = round(1000 * (time.time() - t0) / len(test), 2)
    noisy = predict_probs(test["text_noisy"].astype(str).tolist(), tok, model)

    out = pd.DataFrame({
        "id": test["id"], "text": test["text"], "text_noisy": test["text_noisy"], "true": test["emotion"],
        "pred": [EMOTIONS[i] for i in clean.argmax(1)], "pred_noisy": [EMOTIONS[i] for i in noisy.argmax(1)],
        "confidence": clean.max(1).round(4), "confidence_noisy": noisy.max(1).round(4),
    })
    for j, e in enumerate(EMOTIONS):
        out[f"prob_{e}"] = clean[:, j].round(4)
        out[f"probnoisy_{e}"] = noisy[:, j].round(4)
    out.to_csv(RESULTS_DIR / f"predictions_{tag}_test.csv", index=False)

    log["test_clean_macro_f1"] = round(f1_score(out["true"], out["pred"], average="macro"), 4)
    log["test_noisy_macro_f1"] = round(f1_score(out["true"], out["pred_noisy"], average="macro"), 4)
    (RESULTS_DIR / f"{tag}_training_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"[finetune] best epoch {log['best_epoch']} | test Macro-F1 clean {log['test_clean_macro_f1']} "
          f"noisy {log['test_noisy_macro_f1']}")
    (RESULTS_DIR / f"{tag}_training_log.partial.json").unlink(missing_ok=True)
    resume_p.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=list(HUB_IDS), default="indobert_base")
    ap.add_argument("--skip-frozen", action="store_true")
    ap.add_argument("--skip-finetune", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--train-embeddings", action="store_true", help="also update the word-embedding matrix")
    ap.add_argument("--freeze-layers", type=int, default=0,
                    help="also freeze the embedding block and the lowest N encoder layers (partial fine-tuning)")
    ap.add_argument("--grad-checkpointing", action="store_true", help="recompute activations to save memory")
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    _set_seed(SEED)
    MODELS_DIR.mkdir(exist_ok=True)
    df, _, sub = load_dataset_and_split()
    if not args.skip_frozen:
        stage_frozen(df, args.model)
    if not args.skip_finetune:
        stage_finetune(sub, args.model, args.epochs, args.lr, args.batch_size,
                       freeze_embeddings=not args.train_embeddings, freeze_layers=args.freeze_layers,
                       grad_checkpointing=args.grad_checkpointing)
    return 0


if __name__ == "__main__":
    sys.exit(main())

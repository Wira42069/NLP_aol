"""Crash-and-resume test for transformer fine-tuning (src/train_transformer.py).

Fine-tuning on a shared laptop can die from a native crash that Python cannot catch. stage_finetune therefore
writes resume points; this test checks that a run killed mid-epoch and restarted ends with exactly the same
weights as an uninterrupted run. It uses a tiny random BERT and synthetic reviews, so it needs torch and
transformers (requirements-dev.txt) but no model download, and it is skipped when they are missing.

    pytest -q tests/test_finetune_resume.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import train_transformer as tt  # noqa: E402

WORDS = ("barang bagus cepat rusak kecewa senang suka marah takut sedih kirim lama mantap jelek "
         "puas sekali tidak sangat penjual respon").split()
EMOS = ["anger", "fear", "happy", "love", "sadness"]


def _reviews(n: int, offset: int) -> pd.DataFrame:
    rows = []
    for i in range(n):
        k = i + offset
        text = " ".join(WORDS[(k * 7 + j * 3) % len(WORDS)] for j in range(3 + k % 6))
        rows.append({"id": k, "text": text, "text_noisy": text[::-1], "emotion": EMOS[k % 5]})
    return pd.DataFrame(rows)


@pytest.fixture()
def tiny_model(tmp_path, monkeypatch):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    d = tmp_path / "tiny_bert"
    d.mkdir()
    (d / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]), encoding="utf-8")
    BertTokenizer(str(d / "vocab.txt")).save_pretrained(d)
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=5 + len(WORDS), hidden_size=32, num_hidden_layers=4, num_attention_heads=2,
                     intermediate_size=64, num_labels=5)
    BertForSequenceClassification(cfg).save_pretrained(d)
    monkeypatch.setitem(tt.HUB_IDS, "tiny", "tiny-random-bert")
    monkeypatch.setattr(tt, "_source", lambda tag: str(d))
    monkeypatch.setattr(tt, "RESUME_EVERY", 3)
    monkeypatch.setattr(tt, "wait_for_memory", lambda *a, **k: None)   # the tiny model needs no free-RAM wait
    monkeypatch.setattr(tt, "available_memory_gb", lambda: None)
    counter = {"n": 0}

    def rising_f1(*a, **k):  # every later epoch is "best", so the saved model = weights after the LAST epoch
        counter["n"] += 1
        return counter["n"] / 1000

    monkeypatch.setattr(tt, "f1_score", rising_f1)
    return d


def _run(out: Path, monkeypatch, crash_at: int | None = None) -> bool:
    out.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tt, "MODELS_DIR", out)
    monkeypatch.setattr(tt, "RESULTS_DIR", out)
    real, calls = tt.oom_retry, {"n": 0}

    def crashing(fn, *a, **k):
        if getattr(fn, "__name__", "") == "forward_backward":
            calls["n"] += 1
            if calls["n"] == crash_at:
                raise RuntimeError("SIMULATED CRASH")
        return real(fn, *a, **k)

    monkeypatch.setattr(tt, "oom_retry", crashing)
    sub = {"train": _reviews(80, 0), "val": _reviews(30, 100), "test": _reviews(20, 200)}
    try:
        tt.stage_finetune(sub, "tiny", epochs=2, lr=1e-3, batch_size=8, freeze_layers=2, grad_checkpointing=True)
        return True
    except RuntimeError as e:
        assert "SIMULATED" in str(e)
        return False
    finally:
        monkeypatch.setattr(tt, "oom_retry", real)


def test_resumed_finetuning_matches_uninterrupted_run(tiny_model, tmp_path, monkeypatch):
    from transformers import BertForSequenceClassification

    torch.set_num_threads(2)
    a, b = tmp_path / "uninterrupted", tmp_path / "crashed"
    tt._set_seed(42)
    assert _run(a, monkeypatch)
    tt._set_seed(42)
    assert not _run(b, monkeypatch, crash_at=14)           # 10 steps/epoch: dies in epoch 2 at step 4
    assert (b / "tiny_finetune_resume.pt").exists()         # last resume point: epoch 2, step 3
    tt._set_seed(999)                                       # a new process would not share the old RNG state
    assert _run(b, monkeypatch)
    assert not (b / "tiny_finetune_resume.pt").exists()     # cleaned up after a finished run

    la, lb = (json.loads((d / "tiny_training_log.json").read_text(encoding="utf-8")) for d in (a, b))
    assert la["best_epoch"] == lb["best_epoch"] == 2
    assert (la["restarts_after_crash"], lb["restarts_after_crash"]) == (0, 1)
    assert [h["train_loss"] for h in la["history"]] == [h["train_loss"] for h in lb["history"]]
    wa = BertForSequenceClassification.from_pretrained(a / "tiny_finetuned").state_dict()
    wb = BertForSequenceClassification.from_pretrained(b / "tiny_finetuned").state_dict()
    assert max((wa[k] - wb[k]).abs().max().item() for k in wa) < 1e-6

"""Headless end-to-end test of the Streamlit app (all three pages), with Streamlit's AppTest.

It drives the app the way a seller would: analyse one review, load the demo CSV and run the batch analysis,
then open the evaluation page. It checks that no page raises an exception and that each page shows its key
output. It needs the trained model (models/emotion_model.joblib) and the files in results/; it is skipped
when they are missing.

    pytest -q tests/test_app_smoke.py
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

REVIEW = "Pengiriman cepat, tapi barangnya rusak dan admin tidak ada respon sama sekali. Kesal!"

pytestmark = pytest.mark.skipif(not (ROOT / "models" / "emotion_model.joblib").exists(),
                                reason="trained model not found - run src/train_final.py first")


def _text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [w.value for w in at.warning]
    return "\n".join(str(p) for p in parts)


def _app() -> AppTest:
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    return at


def test_review_inspector_analyses_one_review():
    at = _app()
    at.text_area(key="single_text").input(REVIEW).run()
    assert not at.exception, at.exception
    text = _text(at)
    assert "Overall emotion" in text
    assert any(e in text for e in ("anger", "fear", "happy", "love", "sadness"))


def test_seller_dashboard_runs_on_demo_reviews():
    at = _app()
    at.radio(key="page").set_value("Seller Dashboard").run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Load the demo reviews").click().run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Run analysis").click().run()
    assert not at.exception, at.exception
    assert "batch_results" in at.session_state
    reviews, clauses = at.session_state["batch_results"]
    assert len(reviews) == 50 and len(clauses) > len(reviews)


def test_model_page_shows_results_and_the_transformer_trade_off():
    at = _app()
    at.radio(key="page").set_value("Model & Evaluation").run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 1
    if (ROOT / "results" / "predictions_indobert_base_test.csv").exists():
        assert "so this app runs the small linear model" in _text(at)


UPLOAD_CSV = (
    "id;ulasan;rating\n"
    "1;Pengiriman cepat dan packing rapi, seller ramah. Mantap!;5\n"
    "2;Barang rusak, kurir lama banget. Kecewa berat;1\n"
    "3;Harga murah tapi kualitas jelek, nyesel beli;2\n"
    "4;Admin tidak respon sama sekali, kesal;1\n"
    "5;Sesuai pesanan, suka banget sama bahannya;5\n"
    "6;Takut barangnya palsu, belum dicoba;3\n"
).encode("latin-1")


def test_upload_run_filter_download_keeps_results():
    """Regression test: filtering after an upload used to re-read the file and wipe the results."""
    at = _app()
    at.radio(key="page").set_value("Seller Dashboard").run()
    at.file_uploader[0].set_value(("my_reviews.csv", UPLOAD_CSV, "text/csv")).run()
    assert not at.exception, at.exception
    assert at.session_state["batch_input_name"] == "my_reviews.csv"
    assert list(at.session_state["batch_input"].columns) == ["id", "ulasan", "rating"]  # ';' separator detected
    assert at.selectbox[0].value == "ulasan"                                             # text column guessed
    next(b for b in at.button if b.label == "Run analysis").click().run()
    assert not at.exception, at.exception
    reviews, _ = at.session_state["batch_results"]
    assert len(reviews) == 6
    first = reviews["emotion"].iloc[0]

    # Filter by emotion: the script re-runs with the same uploaded file; the results must survive.
    emo = next(m for m in at.multiselect if m.label == "Emotion")
    emo.set_value([first]).run()
    assert not at.exception, at.exception
    assert "batch_results" in at.session_state, "filtering wiped the analysis results"
    shown = at.dataframe[-1].value
    assert len(shown) == int((reviews["emotion"] == first).sum())
    asp = next(m for m in at.multiselect if m.label == "Aspect")
    asp.set_value(["Shipping"]).run()
    assert not at.exception, at.exception
    assert "batch_results" in at.session_state
    assert len(at.dataframe[-1].value) <= len(shown)

    # Both download buttons are still there after filtering.
    downloads = at.get("download_button")
    assert len(downloads) == 2


def test_indonesian_interface_runs_all_pages():
    at = _app()
    at.radio(key="lang").set_value("Bahasa Indonesia").run()
    assert not at.exception, at.exception
    at.text_area(key="single_text").input(REVIEW).run()
    assert not at.exception, at.exception
    assert "Emosi keseluruhan" in _text(at)
    at.radio(key="page").set_value("Seller Dashboard").run()
    at.button(key="load_demo").click().run()
    at.button(key="run_analysis").click().run()
    assert not at.exception, at.exception
    text = _text(at)
    assert "Apa yang perlu diperbaiki dulu?" in text
    assert "ulasan yang menyebutnya bernada negatif" in text      # priorities are written in Indonesian too
    at.radio(key="page").set_value("Model & Evaluation").run()
    assert not at.exception, at.exception
    assert "Keterbatasan yang diketahui" in _text(at)


def test_punctuation_only_review_is_flagged_not_trusted():
    at = _app()
    at.text_area(key="single_text").input("!!!???...").run()
    assert not at.exception, at.exception
    assert any("has no words" in str(w.value) for w in at.warning)

"""Tokopedia Review Emotion Dashboard - Streamlit app.

Run from the project root::
    streamlit run app/app.py

Pages
-----
1. Review Inspector   one review -> emotion, calibrated confidence, word-level evidence, per-aspect emotions
2. Seller Dashboard   a CSV of reviews -> priorities with evidence, aspect x emotion matrix, review queue
3. Model & Evaluation the measured performance and limitations of the model behind the dashboard

The interface is available in English and Bahasa Indonesia (sidebar). Data values (emotion and aspect
codes in tables and downloads) stay in English so exported files are the same in both languages.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aspects import ASPECTS  # noqa: E402
from inference import EMOTIONS, NEGATIVE, analyse_dataframe, load_analyzer  # noqa: E402
from inference import guess_text_column, read_review_csv as read_uploaded_csv  # noqa: E402
from insights import (ASPECT_NAME_ID, EMOTION_NAME_ID, aspect_emotion_matrix, aspect_summary,  # noqa: E402
                      priorities, strengths)

RESULTS = ROOT / "results"
DEMO_CSV = ROOT / "data" / "demo_reviews.csv"
EMOTION_COLORS = {"anger": "#D62728", "fear": "#9467BD", "happy": "#E0A100", "love": "#E377C2", "sadness": "#4C78A8"}
EMOTION_EMOJI = {"anger": "😠", "fear": "😟", "happy": "😊", "love": "😍", "sadness": "😢"}
EXAMPLES = [
    "Pengiriman super cepat, packing rapi pakai bubble wrap. Seller ramah banget!",
    "Pengiriman cepat, tapi barangnya rusak dan admin tidak ada respon sama sekali. Kesal!",
    "Takut barangnya palsu karena harganya terlalu murah, semoga awet.",
    "Kualitasnya bagus banget, aku cinta sama produk ini, pasti beli lagi!",
    "Sedih, barang yang ditunggu ternyata cacat. Padahal buat kado.",
    "brg udh nyampe tp pakingnya penyok, isinya aman sih. hrga murah",
]
LANGUAGES = ["English", "Bahasa Indonesia"]
PAGES = ["Review Inspector", "Seller Dashboard", "Model & Evaluation"]
PAGE_NAME_ID = {"Review Inspector": "Periksa Ulasan", "Seller Dashboard": "Dasbor Penjual",
                "Model & Evaluation": "Model & Evaluasi"}

st.set_page_config(page_title="Tokopedia Review Emotions", page_icon="💬", layout="wide")


# --------------------------------------------------------------------------- #
# Language
# --------------------------------------------------------------------------- #
def is_id() -> bool:
    return st.session_state.get("lang") == "Bahasa Indonesia"


def tr(en: str, id_: str) -> str:
    """The English or Indonesian version of a UI string, following the sidebar choice."""
    return id_ if is_id() else en


def emo(e: str) -> str:
    """Emotion name for display: 'anger' or, in Indonesian, 'marah (anger)'."""
    return f"{EMOTION_NAME_ID.get(e, e)} ({e})" if is_id() else e


def asp(a: str) -> str:
    return ASPECT_NAME_ID.get(a, a) if is_id() else a


def fixed_format(fn):
    """A widget ``format_func`` with the current language frozen in. Streamlit (and AppTest) may call it
    outside this script run, where ``st.session_state`` is not the user's session."""
    in_id = is_id()
    return lambda v: fn(v, in_id)


def lang_code() -> str:
    return "id" if is_id() else "en"


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the emotion model...")
def get_analyzer():
    return load_analyzer()


@st.cache_data
def read_csv(path: str) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def read_json(path: str) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --------------------------------------------------------------------------- #
# Small UI helpers
# --------------------------------------------------------------------------- #
def emotion_badge(emotion: str, size: str = "1.9rem") -> str:
    return (f"<span style='font-size:{size};font-weight:700;color:{EMOTION_COLORS[emotion]}'>"
            f"{EMOTION_EMOJI[emotion]} {emo(emotion).upper()}</span>")


def probability_chart(probs: dict[str, float]):
    frame = pd.DataFrame({"emotion": [emo(e) for e in probs], "code": list(probs), "probability": list(probs.values())})
    fig = px.bar(frame, x="probability", y="emotion", orientation="h", color="code",
                 color_discrete_map=EMOTION_COLORS, text=frame["probability"].map("{:.0%}".format),
                 category_orders={"emotion": [emo(e) for e in EMOTIONS]})
    fig.update_layout(showlegend=False, height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis_title=None,
                      xaxis_title=tr("probability (sums to 100%)", "probabilitas (total 100%)"))
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_traces(textposition="outside", cliponaxis=False)
    return fig


def highlight_html(tokens: list[tuple[str, float]]) -> str:
    """Tokens coloured by their contribution: blue supports the predicted emotion, orange works against it."""
    if not tokens:
        return ""
    peak = max(abs(s) for _, s in tokens) or 1.0
    spans = []
    for tok, s in tokens:
        a = min(1.0, abs(s) / peak) * 0.75
        rgb = "42,120,214" if s > 0 else "224,138,0"
        tip = f"{s:+.3f}"
        spans.append(f"<span title='{tip}' style='background:rgba({rgb},{a:.2f});padding:2px 3px;"
                     f"border-radius:4px;margin:1px;line-height:2.1'>{html.escape(tok)}</span>")
    return "<div style='font-size:1.05rem'>" + " ".join(spans) + "</div>"


def band_text(band: str, acc: float | None) -> str:
    label = {"high": tr("High confidence", "Keyakinan tinggi"), "medium": tr("Medium confidence", "Keyakinan sedang"),
             "low": tr("Low confidence", "Keyakinan rendah")}[band]
    if acc is None:
        return label
    return tr(f"{label} - on held-out test reviews the model was right **{acc:.0%}** of the time at this level.",
              f"{label} - pada ulasan uji, model benar **{acc:.0%}** dari waktu pada tingkat keyakinan ini.")


# --------------------------------------------------------------------------- #
# Page 1 - Review Inspector
# --------------------------------------------------------------------------- #
def page_single() -> None:
    st.header("🔍 " + tr("Review Inspector", "Periksa Ulasan"))
    st.caption(tr("Paste one customer review (Bahasa Indonesia). The tool predicts the emotion, shows which words "
                  "drove the prediction, and splits the review into aspects with their own emotion.",
                  "Tempel satu ulasan pembeli (Bahasa Indonesia). Alat ini menebak emosinya, menunjukkan kata yang "
                  "paling berpengaruh, dan memecah ulasan per aspek beserta emosinya masing-masing."))
    own = tr("(write my own)", "(tulis sendiri)")

    def _use_example() -> None:
        choice = st.session_state.get("example_choice")
        if choice and choice in EXAMPLES:
            st.session_state["single_text"] = choice

    st.selectbox(tr("Try an example", "Coba contoh"), [own] + EXAMPLES, key="example_choice", on_change=_use_example)
    text = st.text_area(tr("Review text", "Teks ulasan"), key="single_text", height=110,
                        placeholder="contoh: Pengiriman cepat tapi barangnya rusak...")
    if not text.strip():
        st.info(tr("Enter a review above to analyse it.", "Tulis ulasan di atas untuk dianalisis."))
        return

    an = get_analyzer()
    res = an.analyse(text)

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown("**" + tr("Overall emotion", "Emosi keseluruhan") + "**")
        st.markdown(emotion_badge(res["emotion"]), unsafe_allow_html=True)
        st.markdown(band_text(res["band"], res["band_test_accuracy"]))
        if res["no_words"]:
            st.warning(tr("This text has no words (only emoji, numbers or punctuation), so the model has nothing to "
                          "read and this label is a guess. Read the review yourself.",
                          "Teks ini tidak berisi kata (hanya emoji, angka atau tanda baca), jadi model tidak punya "
                          "bahan untuk dibaca dan label ini hanya tebakan. Baca sendiri ulasannya."))
        elif res["mixed"]:
            p1, p2 = res["probs"][res["emotion"]], res["probs"][res["second"]]
            st.warning(tr(f"Mixed / uncertain: **{emo(res['emotion'])}** and **{emo(res['second'])}** are close "
                          f"({p1:.0%} vs {p2:.0%}). Read this review yourself.",
                          f"Campuran / tidak pasti: **{emo(res['emotion'])}** dan **{emo(res['second'])}** hampir "
                          f"sama ({p1:.0%} vs {p2:.0%}). Baca sendiri ulasan ini."))
        c1, c2 = st.columns(2)
        c1.metric(tr("Confidence", "Keyakinan"), f"{res['confidence']:.0%}")
        c2.metric(tr("Polarity", "Polaritas"),
                  tr(res["polarity"], {"negative": "negatif", "positive": "positif"}[res["polarity"]]))
    with right:
        st.markdown("**" + tr("Probability per emotion", "Probabilitas per emosi") + "**")
        st.plotly_chart(probability_chart(res["probs"]), width="stretch", key="single_prob_chart")

    st.subheader(tr("Why this prediction?", "Mengapa prediksi ini?"))
    exp = res["explanation"]
    if exp and exp.get("available"):
        st.markdown(highlight_html(exp["tokens"]), unsafe_allow_html=True)
        st.caption(tr(f"Blue words push toward **{emo(res['emotion'])}**, orange words push away from it (hover for "
                      "the exact contribution). The model is linear, so these contributions add up exactly to its "
                      "score; character n-grams are shared among the words that contain them.",
                      f"Kata biru mendorong ke arah **{emo(res['emotion'])}**, kata oranye menjauhinya (arahkan "
                      "kursor untuk nilai persisnya). Modelnya linear, jadi kontribusi ini dijumlahkan tepat menjadi "
                      "skornya; n-gram karakter dibagi ke kata-kata yang memuatnya."))
        with st.expander(tr("Strongest features and the text the model actually saw",
                            "Fitur terkuat dan teks yang benar-benar dilihat model")):
            st.dataframe(pd.DataFrame(exp["top_features"],
                                      columns=[tr("feature (word or character n-gram)", "fitur (kata atau n-gram karakter)"),
                                               tr("contribution", "kontribusi")]),
                         hide_index=True, width="stretch")
            st.code(an.model_text(text), language=None)
    else:
        st.info(tr("Word-level explanations are only available for linear models.",
                   "Penjelasan per kata hanya tersedia untuk model linear."))

    st.subheader(tr("Aspects in this review", "Aspek dalam ulasan ini"))
    rows = [{tr("clause", "klausa"): c["clause"], tr("aspect", "aspek"): asp(c["aspect"]),
             tr("emotion", "emosi"): f"{EMOTION_EMOJI[c['emotion']]} {emo(c['emotion'])}",
             "confidence": c["confidence"], tr("matched words", "kata yang cocok"): c["evidence"]}
            for c in res["clauses"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"confidence": st.column_config.ProgressColumn(
                     tr("confidence", "keyakinan"), min_value=0.0, max_value=1.0, format="%.2f")})
    st.caption(tr("The review is split at punctuation and contrast words (tapi, namun, padahal...). Aspects come "
                  "from a keyword lexicon with typo-tolerant (edit-distance) matching; each clause gets its own "
                  "emotion prediction, so 'cepat, tapi rusak' can be happy about shipping and angry about quality.",
                  "Ulasan dipecah pada tanda baca dan kata pertentangan (tapi, namun, padahal...). Aspek dikenali "
                  "dari kamus kata kunci yang tahan salah ketik; tiap klausa mendapat prediksi emosinya sendiri, "
                  "jadi 'cepat, tapi rusak' bisa senang soal pengiriman dan marah soal kualitas."))


# --------------------------------------------------------------------------- #
# Page 2 - Seller Dashboard
# --------------------------------------------------------------------------- #
def render_batch_results(reviews: pd.DataFrame, clauses: pd.DataFrame) -> None:
    n = len(reviews)
    counts = reviews["emotion"].value_counts().reindex(EMOTIONS, fill_value=0)
    neg_share = reviews["emotion"].isin(NEGATIVE).mean()
    check = reviews[(reviews["confidence_band"] == "low") | reviews["mixed_or_uncertain"]]

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(tr("Reviews analysed", "Ulasan dianalisis"), f"{n:,}")
    c2.metric(tr("Negative emotion", "Emosi negatif"), f"{neg_share:.0%}",
              help=tr("Predicted anger, fear or sadness", "Diprediksi marah, takut atau sedih"))
    c3.metric(tr("Most common emotion", "Emosi terbanyak"), f"{EMOTION_EMOJI[counts.idxmax()]} {emo(counts.idxmax())}")
    c4.metric(tr("Needs a human look", "Perlu dicek manusia"), f"{len(check):,}",
              help=tr("Low confidence, two emotions almost tied, or no words",
                      "Keyakinan rendah, dua emosi hampir seimbang, atau tanpa kata"))

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.markdown("#### " + tr("What should I fix first?", "Apa yang perlu diperbaiki dulu?"))
        pr = priorities(clauses, lang=lang_code())
        if not pr:
            st.success(tr("No aspect has enough negative mentions to flag.",
                          "Tidak ada aspek dengan cukup banyak keluhan untuk ditandai."))
        for i, p in enumerate(pr, 1):
            st.markdown(f"{i}. {p['text']}")
            if p["evidence"]:
                with st.expander(tr("Show what customers wrote", "Lihat tulisan pembeli")):
                    for e in p["evidence"]:
                        st.markdown(f"> {e}")
        for s in strengths(clauses, lang=lang_code()):
            st.markdown(f"⭐ {s['text']}")
    with right:
        st.markdown("#### " + tr("Emotion breakdown", "Sebaran emosi"))
        frame = counts.rename_axis("code").reset_index(name="reviews")
        frame["emotion"] = frame["code"].map(emo)
        fig = px.bar(frame, x="emotion", y="reviews", color="code", color_discrete_map=EMOTION_COLORS,
                     text=frame["reviews"].map(lambda v: f"{v} ({v / n:.0%})"),
                     category_orders={"emotion": [emo(e) for e in EMOTIONS]},
                     labels={"emotion": tr("emotion", "emosi"), "reviews": tr("reviews", "ulasan")})
        fig.update_layout(showlegend=False, height=300, margin=dict(l=10, r=10, t=10, b=10))
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(fig, width="stretch", key="batch_emotion_chart")

    st.markdown("#### " + tr("Aspect x emotion (clause level)", "Aspek x emosi (tingkat klausa)"))
    mat = aspect_emotion_matrix(clauses)
    if mat.values.sum() == 0:
        st.info(tr("No aspect keywords found in these reviews.", "Tidak ada kata kunci aspek dalam ulasan ini."))
    else:
        shown_mat = mat.rename(index=asp, columns=emo)
        heat = px.imshow(shown_mat, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                         labels=dict(x=tr("Emotion", "Emosi"), y=tr("Aspect", "Aspek"), color=tr("Clauses", "Klausa")))
        heat.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(heat, width="stretch", key="batch_matrix_chart")
        summ = aspect_summary(clauses)
        if not summ.empty:
            st.dataframe(summ.drop(columns=["enough_data"]), hide_index=True, width="stretch",
                         column_config={
                             "negative_share": st.column_config.ProgressColumn(
                                 tr("negative share", "porsi negatif"), min_value=0.0, max_value=1.0, format="%.2f"),
                             "positive_share": st.column_config.ProgressColumn(
                                 tr("positive share", "porsi positif"), min_value=0.0, max_value=1.0, format="%.2f")})

    st.markdown("#### " + tr("Needs a human look", "Perlu dicek manusia"))
    st.caption(tr("Low-confidence or mixed predictions. Reading these first avoids acting on the model's weakest calls.",
                  "Prediksi dengan keyakinan rendah atau campuran. Baca ini dulu agar tidak bertindak berdasarkan "
                  "tebakan terlemah model."))
    st.dataframe(check[["review", "emotion", "second_emotion", "confidence", "aspects"]], hide_index=True,
                 width="stretch", column_config={"confidence": st.column_config.ProgressColumn(
                     "confidence", min_value=0.0, max_value=1.0, format="%.2f")})

    st.markdown("#### " + tr("All reviews", "Semua ulasan"))
    f1, f2 = st.columns(2)
    emo_f = f1.multiselect(tr("Emotion", "Emosi"), EMOTIONS, default=[], key="filter_emotion",
                           format_func=fixed_format(lambda e, i: f"{EMOTION_NAME_ID.get(e, e)} ({e})" if i else e))
    asp_f = f2.multiselect(tr("Aspect", "Aspek"), ASPECTS, default=[], key="filter_aspect",
                           format_func=fixed_format(lambda a, i: ASPECT_NAME_ID.get(a, a) if i else a))
    view = reviews
    if emo_f:
        view = view[view["emotion"].isin(emo_f)]
    if asp_f:
        view = view[view["aspects"].apply(lambda s: any(a in s for a in asp_f))]
    st.dataframe(view.drop(columns=[c for c in view.columns if c.startswith("prob_")]), hide_index=True,
                 width="stretch", column_config={"confidence": st.column_config.ProgressColumn(
                     "confidence", min_value=0.0, max_value=1.0, format="%.2f")})
    d1, d2 = st.columns(2)
    d1.download_button(tr("Download review-level results (CSV)", "Unduh hasil per ulasan (CSV)"),
                       reviews.to_csv(index=False).encode("utf-8"), "review_emotions.csv", "text/csv")
    d2.download_button(tr("Download clause-level aspects (CSV)", "Unduh aspek per klausa (CSV)"),
                       clauses.to_csv(index=False).encode("utf-8"), "review_aspects.csv", "text/csv")


def page_batch() -> None:
    st.header("📊 " + tr("Seller Dashboard", "Dasbor Penjual"))
    st.caption(tr("Upload a CSV export of your reviews (one review per row). Everything runs on this server's CPU; "
                  "nothing is stored.",
                  "Unggah file CSV berisi ulasan toko Anda (satu ulasan per baris). Semua diproses di CPU server ini; "
                  "tidak ada yang disimpan."))

    uploaded = st.file_uploader(tr("CSV file with a review text column", "File CSV dengan kolom teks ulasan"),
                                type=["csv"])
    # Streamlit re-runs this script on every widget interaction (a filter, a download button...). Only a
    # *new* upload may replace the data and clear the results - otherwise filtering would wipe them.
    if uploaded is not None and st.session_state.get("batch_upload_id") != uploaded.file_id:
        st.session_state["batch_upload_id"] = uploaded.file_id
        try:
            st.session_state["batch_input"] = read_uploaded_csv(uploaded.getvalue())
            st.session_state["batch_input_name"] = uploaded.name
            st.session_state.pop("batch_results", None)
        except Exception as exc:  # noqa: BLE001 - show any parsing problem to the user
            st.error(tr(f"Could not read this file: {exc}", f"File ini tidak bisa dibaca: {exc}"))
    if DEMO_CSV.exists() and st.button(tr("Load the demo reviews", "Muat ulasan contoh"), key="load_demo"):
        st.session_state["batch_input"] = pd.read_csv(DEMO_CSV)
        st.session_state["batch_input_name"] = DEMO_CSV.name
        st.session_state.pop("batch_results", None)

    data = st.session_state.get("batch_input")
    if data is None:
        st.info(tr("Upload a CSV or load the demo reviews (50 hand-written reviews, not from the training data).",
                   "Unggah CSV atau muat ulasan contoh (50 ulasan tulisan tim, bukan dari data latih)."))
        return
    st.write(f"**{st.session_state.get('batch_input_name', 'data')}** - {len(data):,} " + tr("rows", "baris"))
    idx = list(data.columns).index(guess_text_column(data))
    column = st.selectbox(tr("Which column contains the review text?", "Kolom mana yang berisi teks ulasan?"),
                          list(data.columns), index=idx)
    st.dataframe(data.head(3), width="stretch", hide_index=True)

    if st.button(tr("Run analysis", "Jalankan analisis"), type="primary", key="run_analysis"):
        bar = st.progress(0.0, text=tr("Predicting emotions and aspects...", "Memprediksi emosi dan aspek..."))
        reviews, clauses = analyse_dataframe(data, column, get_analyzer(),
                                             progress=lambda p: bar.progress(min(float(p), 1.0)))
        bar.empty()
        st.session_state["batch_results"] = (reviews, clauses)
    if "batch_results" in st.session_state:
        render_batch_results(*st.session_state["batch_results"])


# --------------------------------------------------------------------------- #
# Page 3 - Model & Evaluation
# --------------------------------------------------------------------------- #
def page_model() -> None:
    st.header("🧪 " + tr("Model & Evaluation", "Model & Evaluasi"))
    st.caption(tr("How good is the model behind this dashboard, and where does it fail? All numbers below are read "
                  "from files produced by the evaluation scripts in `src/` - nothing is typed by hand.",
                  "Seberapa baik model di balik dasbor ini, dan di mana ia gagal? Semua angka di bawah dibaca dari "
                  "file hasil skrip evaluasi di `src/` - tidak ada yang diketik manual."))
    meta = read_json(str(ROOT / "models" / "emotion_model_meta.json")) or {}
    if meta:
        t = meta["test"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Macro-F1", f"{t['macro_f1']:.3f}", help=f"95% bootstrap CI {t['macro_f1_ci95']}")
        c2.metric(tr("Test accuracy", "Akurasi uji"), f"{t['accuracy']:.1%}")
        c3.metric(tr("Macro-F1 with typos", "Macro-F1 dengan salah ketik"), f"{t['macro_f1_noisy']:.3f}")
        c4.metric(tr("Calibration error (ECE)", "Galat kalibrasi (ECE)"), f"{t['ece']:.3f}",
                  help=tr("0 = confidence matches accuracy exactly", "0 = keyakinan sama persis dengan akurasi"))
        st.markdown(tr(f"**Deployed model:** `{meta['config_label']}` - selected by 5-fold cross-validation "
                       f"(CV Macro-F1 {meta['cv_macro_f1_mean']:.3f} ± {meta['cv_macro_f1_std']:.3f}); "
                       f"{t['ms_per_review_cpu']:.2f} ms per review on CPU, {t['model_size_mb']} MB.",
                       f"**Model yang dipakai:** `{meta['config_label']}` - dipilih dengan validasi silang 5 lipatan "
                       f"(CV Macro-F1 {meta['cv_macro_f1_mean']:.3f} ± {meta['cv_macro_f1_std']:.3f}); "
                       f"{t['ms_per_review_cpu']:.2f} ms per ulasan di CPU, {t['model_size_mb']} MB."))
        if meta.get("probability_layer"):
            st.caption(tr("Confidence values: ", "Nilai keyakinan: ") + f"{meta['probability_layer']}.")

    comp = read_csv(str(RESULTS / "final_test_comparison.csv"))
    if comp is not None:
        st.markdown("#### " + tr("Test-set comparison (models chosen by cross-validation before the test set was "
                                 "opened)", "Perbandingan pada data uji (model dipilih dengan validasi silang sebelum "
                                 "data uji dibuka)"))
        cols = [c for c in ["model", "macro_f1", "macro_f1_ci95", "accuracy", "macro_f1_noisy", "ece",
                            "ms_per_review_cpu", "model_size_mb"] if c in comp.columns]
        shown = comp[cols].copy()
        for c in ("ms_per_review_cpu", "model_size_mb"):  # not applicable to the majority-class floor
            if c in shown.columns:
                shown[c] = shown[c].map(lambda v: "-" if pd.isna(v) else f"{v:g}")
        st.dataframe(shown, hide_index=True, width="stretch")
        # A transformer may score higher than the deployed model: say why the app still uses the small model.
        sig = read_csv(str(RESULTS / "final_significance.csv"))
        if "key" in comp.columns and sig is not None and "key" in sig.columns:
            dep = comp[comp["key"] == "deployed"]
            better = comp[comp["key"].astype(str).str.endswith("finetuned") & (comp["macro_f1"] > dep["macro_f1"].max())]
            for _, r in better.iterrows():
                s = sig[sig["key"] == r["key"]]
                if len(s) and len(dep):
                    p = float(s["mcnemar_p_value"].iloc[0])
                    f_big, f_dep = r["macro_f1"], dep["macro_f1"].iloc[0]
                    ms_big, ms_dep = r["ms_per_review_cpu"], dep["ms_per_review_cpu"].iloc[0]
                    mb_big, mb_dep = r["model_size_mb"], dep["model_size_mb"].iloc[0]
                    st.caption(tr(
                        f"{r['model']} scores higher (Macro-F1 {f_big:.3f} vs. {f_dep:.3f}; "
                        f"McNemar p = {p:.3f}, {'not ' if p >= 0.05 else ''}significant at 0.05). It needs "
                        f"{ms_big:.0f} ms per review instead of {ms_dep:.1f} ms and {mb_big:.0f} MB instead of "
                        f"{mb_dep} MB, so this app runs the small linear model (technical report, section 7.2).",
                        f"{r['model']} mendapat skor lebih tinggi (Macro-F1 {f_big:.3f} vs. {f_dep:.3f}; "
                        f"McNemar p = {p:.3f}, {'tidak ' if p >= 0.05 else ''}signifikan pada 0,05). Model itu butuh "
                        f"{ms_big:.0f} ms per ulasan, bukan {ms_dep:.1f} ms, dan {mb_big:.0f} MB, bukan {mb_dep} MB, "
                        "jadi aplikasi ini memakai model linear kecil (laporan teknis, bagian 7.2)."))

    figs = [("fig_experiments.png", tr("Cross-validated experiments (B0 baseline vs. E1-E6)",
                                       "Eksperimen validasi silang (baseline B0 vs. E1-E6)")),
            ("fig_confusion_deployed.png", tr("Confusion matrix of the deployed model", "Matriks konfusi model")),
            ("fig_robustness_curve.png", tr("Robustness to typos", "Ketahanan terhadap salah ketik")),
            ("fig_reliability.png", tr("Calibration (reliability diagram)", "Kalibrasi (diagram reliabilitas)")),
            ("fig_error_phenomena.png", tr("Which language phenomena cause errors?",
                                           "Fenomena bahasa apa yang menyebabkan kesalahan?")),
            ("fig_risk_coverage.png", tr("How far can high-confidence predictions be trusted?",
                                         "Seberapa jauh prediksi berkeyakinan tinggi bisa dipercaya?"))]
    present = [(f, c) for f, c in figs if (RESULTS / f).exists()]
    for i in range(0, len(present), 2):
        cols = st.columns(2)
        for col, (f, cap) in zip(cols, present[i:i + 2]):
            col.markdown(f"**{cap}**")
            col.image(str(RESULTS / f), width="stretch")

    bands = read_csv(str(RESULTS / "confidence_bands.csv"))
    bt = read_csv(str(RESULTS / "behavioral_summary.csv"))
    c1, c2 = st.columns(2)
    if bands is not None:
        c1.markdown("#### " + tr("Accuracy per confidence band (test)", "Akurasi per tingkat keyakinan (uji)"))
        c1.dataframe(bands, hide_index=True, width="stretch")
    if bt is not None:
        c2.markdown("#### " + tr("Behavioural tests (negation, slang, sarcasm...)",
                                 "Uji perilaku (negasi, slang, sarkasme...)"))
        c2.dataframe(bt, hide_index=True, width="stretch")

    st.markdown("#### " + tr("Known limitations", "Keterbatasan yang diketahui"))
    st.markdown(tr("""
- **Emotion labels are subjective.** happy vs. love and fear vs. sadness are the most confused pairs, and the
  label-noise audit found reviews whose gold label is itself debatable.
- **Negation, sarcasm and mixed reviews** remain hard for a bag-of-n-grams model (see the behavioural tests).
- **One dataset, one platform:** PRDECT-ID is Tokopedia reviews from 29 categories collected once; other shops,
  platforms or newer slang may behave differently.
- **Aspects come from a keyword lexicon.** Clauses with no keyword are left unassigned rather than guessed.
- **Clause emotions** come from a model trained on whole reviews, so very short clauses are less reliable.
- **English reviews** are outside the training data; predictions on them are unreliable.
""", """
- **Label emosi bersifat subjektif.** senang vs. cinta dan takut vs. sedih paling sering tertukar, dan audit
  label menemukan ulasan yang label aslinya sendiri masih bisa diperdebatkan.
- **Negasi, sarkasme dan ulasan campuran** masih sulit bagi model berbasis n-gram (lihat uji perilaku).
- **Satu dataset, satu platform:** PRDECT-ID berisi ulasan Tokopedia dari 29 kategori yang dikumpulkan sekali;
  toko, platform atau slang yang lebih baru bisa berperilaku berbeda.
- **Aspek berasal dari kamus kata kunci.** Klausa tanpa kata kunci dibiarkan tanpa aspek, tidak ditebak.
- **Emosi per klausa** berasal dari model yang dilatih pada ulasan utuh, jadi klausa yang sangat pendek kurang
  andal.
- **Ulasan berbahasa Inggris** di luar data latih; prediksinya tidak andal.
"""))


# --------------------------------------------------------------------------- #
def main() -> None:
    with st.sidebar:
        st.radio("Language / Bahasa", LANGUAGES, key="lang", horizontal=True)
    st.title("💬 " + tr("Tokopedia Review Emotion Dashboard", "Dasbor Emosi Ulasan Tokopedia"))
    if not (ROOT / "models" / "emotion_model.joblib").exists():
        st.error(tr("Model not found. Run `python src/experiments.py` and then `python src/train_final.py`.",
                    "Model tidak ditemukan. Jalankan `python src/experiments.py` lalu `python src/train_final.py`."))
        st.stop()
    with st.sidebar:
        page = st.radio(tr("Page", "Halaman"), PAGES, key="page",
                        format_func=fixed_format(lambda p, i: PAGE_NAME_ID[p] if i else p))
        meta = read_json(str(ROOT / "models" / "emotion_model_meta.json")) or {}
        st.divider()
        st.markdown("**" + tr("What this does", "Fungsi alat ini") + "**")
        st.caption(tr("Classifies Indonesian product reviews into 5 emotions (anger, fear, happy, love, sadness) "
                      "and links them to what the customer talks about (shipping, quality, packaging, price, "
                      "seller service).",
                      "Mengelompokkan ulasan produk berbahasa Indonesia ke 5 emosi (marah, takut, senang, cinta, "
                      "sedih) dan menghubungkannya dengan hal yang dibahas pembeli (pengiriman, kualitas, kemasan, "
                      "harga, pelayanan penjual)."))
        if meta:
            st.caption(tr("Model", "Model") + f": {meta['config_label']}  \nTest Macro-F1 {meta['test']['macro_f1']:.3f}")
    {"Review Inspector": page_single, "Seller Dashboard": page_batch, "Model & Evaluation": page_model}[page]()


if __name__ == "__main__":
    main()

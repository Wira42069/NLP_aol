# User / Practical Evaluation Protocol (brief section 15; report section 8)

Two complementary evaluations. Both are **run by the team with real people**; the scripts only score what
you record. Never fill these files from memory or with invented answers (brief section 19).

| Evaluation | Question it answers | Record in | Scored by |
|---|---|---|---|
| A. Seller usability study (3-5 people, ~20 min each) | Can a seller find what to fix, and do they understand / trust the output? | `data/user_study_responses.csv` | `python src/practical_eval.py --study` |
| B. Human agreement check (2 annotators, 40 reviews, ~25 min each) | How subjective is the task? Is the model close to human agreement? | `data/human_agreement_sample.csv` | `python src/practical_eval.py --agreement` |

---

## A. Seller usability study

**Participants.** Ideally people who sell online (UMKM sellers, family members with a shop, campus
entrepreneurs); otherwise students who shop on Tokopedia. Record who they are, not their names.

**Setup.** `streamlit run app/app.py` (or the deployed link), the demo CSV `data/demo_reviews.csv`, a timer.
Explain the goal in two sentences; do **not** explain the UI. Ask them to think aloud. Let them choose the interface language
(sidebar: English / Bahasa Indonesia) and note which one they used.

### Tasks (record success = yes / partial / no, time in seconds, and where they hesitated)

| ID | Task (read aloud) | Success criterion |
|---|---|---|
| T1 | "Load the demo reviews and tell me which part of the business customers are most unhappy about." | Names the top aspect in "What should I fix first?" |
| T2 | "Show me two reviews that prove it." | Opens the evidence quotes or filters the table by that aspect |
| T3 | "Which reviews should you read yourself because the tool is unsure?" | Finds the "Needs a human look" table |
| T4 | "Paste one review you wrote yourself (or this one: *Pengiriman cepat tapi barangnya rusak*). Why did the tool decide that emotion?" | Explains using the highlighted words or the aspect table |
| T5 | "Download the results." | Downloads a CSV |

### Questionnaire (after the tasks)

**System Usability Scale** (Brooke, 1996), Indonesian wording; 1 = sangat tidak setuju ... 5 = sangat setuju.

| # | Item |
|---|---|
| SUS1 | Saya rasa saya akan sering menggunakan aplikasi ini. |
| SUS2 | Aplikasi ini terlalu rumit. |
| SUS3 | Aplikasi ini mudah digunakan. |
| SUS4 | Saya butuh bantuan orang teknis untuk bisa memakai aplikasi ini. |
| SUS5 | Fitur-fitur di aplikasi ini terintegrasi dengan baik. |
| SUS6 | Ada terlalu banyak hal yang tidak konsisten di aplikasi ini. |
| SUS7 | Kebanyakan orang akan cepat belajar memakai aplikasi ini. |
| SUS8 | Aplikasi ini merepotkan untuk digunakan. |
| SUS9 | Saya merasa yakin saat menggunakan aplikasi ini. |
| SUS10 | Saya perlu belajar banyak hal sebelum bisa memakai aplikasi ini. |

**Task-specific items** (same 1-5 scale)

| # | Item | Measures |
|---|---|---|
| U1 | Hasil emosi yang ditampilkan sesuai dengan yang saya baca di ulasan. | perceived accuracy |
| U2 | Rekomendasi "apa yang harus diperbaiki dulu" berguna untuk toko saya. | usefulness |
| U3 | Saya mengerti *kenapa* aplikasi memilih emosi itu (kata yang disorot). | interpretability |
| U4 | Saya tahu kapan harus percaya dan kapan harus membaca ulasannya sendiri. | calibrated trust |

**Open questions:** (O1) What was most useful? (O2) What was confusing or wrong? (O3) What is missing for
you to use it every week? (O4) Would you pay for / use this instead of reading reviews yourself? Why?

Record everything in `data/user_study_responses.csv` (one row per participant; the header is already there).

---

## B. Human agreement check

`data/human_agreement_sample.csv` holds 40 test reviews (stratified, model and gold labels hidden).
Two team members (or a team member and a seller) **independently** write one emotion per review in
`annotator_1` and `annotator_2` (anger / fear / happy / love / sadness) without discussing. The script then
reports Cohen's kappa between the two humans, between each human and the PRDECT-ID label, and between the
model and the PRDECT-ID label on the same 40 reviews - i.e. how close the model is to human agreement.

---

## Results summary (fill after running `python src/practical_eval.py`)

| | Value | Source |
|---|---|---|
| Participants (role) | | `data/user_study_responses.csv` |
| Mean SUS (0-100), SD | | `results/user_study_summary.json` |
| Task success T1-T5 | | `results/user_study_summary.json` |
| U1-U4 means | | `results/user_study_summary.json` |
| Human-human kappa | | `results/human_agreement.json` |
| Model-gold kappa (same 40 reviews) | | `results/human_agreement.json` |

**Observations (where people got stuck, what they misread):**
-

**Changes made because of the feedback / changes not made and why:**
-

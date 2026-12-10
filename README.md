# Tokopedia Review Emotion & Aspect Dashboard

Shows a small online seller **how** customers feel (anger, fear, happy, love, sadness) and **what about**
(shipping, product quality, packaging, price, seller service). It reads free-text Indonesian marketplace
reviews and runs on an ordinary laptop CPU.

*COMP6885001 Natural Language Processing - final project.* The full write-up is
[`docs/technical_report.md`](docs/technical_report.md); every number in it comes from [`docs/report_tables.md`](docs/report_tables.md),
which `src/make_report_tables.py` generates from `results/`.

- **Data:** PRDECT-ID (Sutoyo et al., 2022): 5,400 Tokopedia reviews labelled with one of five emotions;
  5,246 remain after near-duplicate removal.
- **Model (deployed):** raw text -> TF-IDF word 1-2-grams + character 3-5-grams -> multinomial logistic
  regression (C = 1, balanced class weights) -> temperature scaling. It was **chosen by 5-fold
  cross-validation** over 58 configurations: baseline B0, experiments E1-E5, coordinate-descent passes and
  an ablation. Frozen (E6) and fine-tuned (E7) IndoBERT are the transformer comparison.
- **Aspects:** each review is split into clauses, each clause gets an aspect (lexicon + typo-tolerant fuzzy
  matching) and its own emotion.
- **App:** Streamlit, three pages: Review Inspector, Seller Dashboard, Model & Evaluation.

## Results (held-out test set: 525 reviews)

CPU timings are medians of repeated passes on a shared laptop and vary 2-5x between runs; compare orders of magnitude only (report Table 6.3).

| Model | Macro-F1 [95 % CI] | Accuracy | Macro-F1, typo copy | ECE | CPU ms / review | Size |
|---|---|---|---|---|---|---|
| Majority class | 0.099 | 0.328 | 0.099 | - | - | - |
| B0 baseline: raw text, TF-IDF unigrams + LogReg | 0.572 [0.528, 0.619] | 0.623 | 0.551 | 0.062 | 0.01 | 0.2 MB |
| Previous system: OVR LightGBM | 0.598 [0.552, 0.639] | 0.636 | 0.580 | 0.043 | 0.46 | 16.3 MB |
| Greedy pass-1 choice: cleaned text, C = 0.3 | 0.618 [0.575, 0.657] | 0.642 | 0.599 | 0.059 | 0.30 | 1.2 MB |
| **Deployed: raw text, word+char TF-IDF, LR C = 1** | 0.632 [0.590, 0.672] | 0.661 | 0.605 | 0.064 | 0.26 | 1.4 MB |
| IndoBERT-base, frozen + LogReg (E6) | 0.593 [0.546, 0.633] | 0.623 | 0.563 | 0.039 | 88.5 | ~500 MB |
| IndoBERT-base, fine-tuned on CPU (E7; top 6 layers, 3 epochs) | **0.667 [0.623, 0.706]** | **0.701** | **0.636** | 0.096 | 51.3 | 498 MB |

- **Fine-tuned IndoBERT is the most accurate model, but its lead is not significant and it is expensive.**
  It beats the deployed model by +0.035 Macro-F1 (bootstrap 95 % CI -0.010 to +0.078; McNemar p = 0.071),
  mostly on negated reviews (error rate 34 % vs. 46 %). It costs 65 min of CPU training, ~100-400x slower
  inference and a 350x larger model; INT8 quantisation makes it 3x faster and half the size at the same
  accuracy, still ~100x slower than the linear model. Its probabilities are over-confident (ECE 0.096) until
  a temperature fitted on its validation set brings them to 0.068 (deployed: 0.064). A power analysis shows
  525 test reviews detect a gap of this size only ~44 % of the time, so the comparison is inconclusive, not
  a tie. It also degrades faster under heavy typos: at 50 %
  misspelled words it keeps 79 % of its Macro-F1, against 93 % for the deployed model. It is steadier under
  slang. The app therefore uses the linear model (report section 7.2). Frozen IndoBERT features (0.593) do
  not beat it.

- **The deployed model beats B0 by +0.060 Macro-F1** (paired bootstrap 95 % CI [0.023, 0.097]; McNemar
  p = 0.033). Its +0.034 over the previous LightGBM system is not significant, but it is about 12x
  smaller, its probabilities sum to 1, and it can be explained word by word.
- **Selection found and fixed its own mistake.** The greedy stages chose cleaned text. An ablation showed
  that cleaning *hurts* once character n-grams are used. Coordinate descent, still CV only, moved to raw
  text: CV 0.618 -> 0.634.
- **89 % of the errors stay within the same polarity** (sadness<->fear, happy<->love). It tells positive
  from negative correctly 96.4 % of the time.
- **Confidence is meaningful:** test accuracy is 42 % below 0.5 confidence and 81 % above 0.7. The most
  confident half of the predictions is 79 % accurate.
- **Robustness:** with typos in 30 % of the words, Macro-F1 drops by 0.018, against 0.056 for B0.
- **Weak spots:** negation raises the error rate 1.8x (Fisher p < 0.001). The model fails all
  "negated negative" probes (*"Tidak mengecewakan"*, "not disappointing"). Negation-scope `NEG_` features
  did not fix it (+0.004 CV, p = 0.14; not adopted), and neither did a 15k-entry slang dictionary
  (report Table 6.2b). English reviews are out of domain.
- **Other typo kinds** (keyboard neighbours, swapped letters, missing spaces, sound-alike spellings): the
  deployed model keeps 95-99 % of its Macro-F1 at 20 % corrupted words.
- **Leakage audit:** 3 test reviews have a near-duplicate in train+val; without them test Macro-F1 is
  0.631 instead of 0.632.

Source files: `results/final_test_comparison.csv`, `final_significance.csv`, `experiments_selected.json`,
`error_summary.json`, `confidence_bands.csv`, `robustness_curve.csv`, `error_phenomena.csv`,
`behavioral_summary.csv`, `extra_experiments_cv.csv`, `indobert_extras.json`, `power_analysis.json`,
`typo_variants.csv`, `leakage_audit.json`, `edge_case_tests.json`.

## Run the app

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt   # pandas, numpy, scikit-learn 1.7.2, scipy, joblib, streamlit, plotly
streamlit run app/app.py
```

The app needs only `models/emotion_model.joblib` (1.4 MB, committed) and the files in `results/`. It does
not need a GPU, PyTorch or any model download. For the batch page, use `data/demo_reviews.csv`
(50 hand-written reviews, not from PRDECT-ID) or upload any CSV that has a review-text column (`,` `;` tab
or `|` separated, UTF-8 or Latin-1). The sidebar switches the interface between English and Bahasa
Indonesia.

## Reproduce every number

```bash
pip install -r requirements-dev.txt          # + datasketch, matplotlib, lightgbm, gensim, pytest, torch, transformers
```

| Step | Command | Output | Time (laptop CPU) |
|---|---|---|---|
| 1. Data | put the PRDECT-ID CSV in `data/raw/`, then `python src/data_loader.py` | `data/processed/dataset.csv`, `split.json` (de-dup, 10 % test, 5 CV folds, typo copy) | < 1 min |
| 2. Dataset analysis | `python src/dataset_analysis.py` | `results/eda_extended.json`, `distinctive_words.csv`, figures | < 1 min |
| 3. Experiments B0, E1-E5, coordinate descent, ablation | `python src/experiments.py` | `results/experiments_cv*.csv`, `experiments_selected.json`, figures | ~45 min from scratch (LightGBM alone 16 min) |
| 4. IndoBERT features (E6) | `python src/train_transformer.py --skip-finetune` then `python src/experiments.py --e6-only` | `models/indobert_base_frozen_emb*.npy`, E6 rows | ~10 min (8.5 min encoding) |
| 5. IndoBERT fine-tuning (E7) | `python src/train_transformer.py --skip-frozen --freeze-layers 6 --grad-checkpointing` | `results/indobert_base_training_log.json`, test predictions | ~65 min, 3.4 GB peak; resumes after a crash (rerun the same command) |
| 6. Final models + test set | `python src/train_final.py` | deployed model, `final_test_comparison.csv`, significance, robustness, calibration | ~7 min (+ IndoBERT passes) |
| 7. Error analysis | `python src/evaluate.py` | phenomena, confidence bands, behavioural tests, label-noise audit, `errors.csv` | < 1 min |
| 8. Aspect evaluation | `python src/aspects.py --evaluate` | `results/aspect_eval.json` (+ gold scores once `data/aspect_gold.csv` is labelled) | < 1 min |
| 8b. Follow-up analyses | `python src/extra_experiments.py`, `src/typo_variants.py [--indobert]`, `src/leakage_audit.py`, `src/power_analysis.py`, `src/indobert_extras.py`, `src/edge_cases.py` | E1b/E8 CV checks, typo kinds, leakage audit, power, IndoBERT temperature + INT8, edge cases and demo check | ~2 min each without IndoBERT; ~10 min with it |
| 9. Report tables | `python src/make_report_tables.py` | `docs/report_tables.md` | seconds |
| 10. Tests | `pytest -q` | 45 tests: 38 unit, 1 fine-tuning crash-and-resume (skipped without torch), 6 headless app tests | ~1-2 min |

Seeds are fixed (42) and the split is committed, so steps 3-9 reproduce the same numbers. Step 3 caches
per-fold scores in `models/cv_cache.json`; use `--no-cache` to recompute everything.

## Repository map

```
app/app.py                 Streamlit app (3 pages)
src/data_loader.py         loading, MinHash de-duplication, split, typo injection
src/preprocess.py          normalisation presets (TextNormalizer, used inside the model pipeline)
src/experiments.py         B0 + E1-E6 under 5-fold CV, coordinate-descent model selection, ablation
src/train_transformer.py   IndoBERT frozen features + (partial) fine-tuning on CPU
src/train_final.py         finalists on the test set: CIs, significance, robustness, calibration
src/calibration.py         temperature scaling wrapper
src/evaluate.py            error analysis, confidence bands, behavioural tests, label-noise audit
src/aspects.py             clause splitting + lexicon/fuzzy aspect tagging (+ rejected FastText variant)
src/inference.py           EmotionAnalyzer used by the app: probabilities, bands, word-level explanation
src/insights.py            aspect x emotion summaries and "what to fix first" priorities with evidence
src/practical_eval.py      SUS / task-success scoring and Cohen's kappa for the human evaluation
src/dataset_analysis.py    extended EDA for the report
src/make_report_tables.py  results/ -> docs/report_tables.md
src/extra_experiments.py   follow-up CV checks: 15k slang dictionary (E1b), negation scope NEG_ (E8)
src/typo_variants.py       robustness to keyboard / transposition / missing-space / phonetic typos
src/leakage_audit.py       punctuation-stripped near-duplicate audit across the split
src/power_analysis.py      power of the McNemar comparison with fine-tuned IndoBERT
src/indobert_extras.py     IndoBERT temperature scaling (validation split) + INT8 quantisation benchmark
src/edge_cases.py          automated edge-case checks + demo-review check table
src/label_helper.py        terminal helper for the team's manual labelling (records only what a person types)
src/train_baseline.py      LEGACY: the previous LightGBM system (kept for the comparison)
data/behavioral_tests.csv  44 CheckList-style probes (negation, slang, sarcasm, code-switching, ...)
docs/                      technical report, AI usage log, user-study protocol, demo script
results/legacy_lightgbm/   outputs of the previous system (kept, not used by the new pipeline)
```

## Still to do by the team (cannot be done by code or AI)

`python src/label_helper.py {aspects|agreement|errors|noise|demo}` walks through the labelling tasks below one row
at a time, validates the answers and saves after each one (it records only what you type).

| Task | File | Used in |
|---|---|---|
| Label `error_category` for 40 sampled errors, then `python src/evaluate.py --report-examples` | `results/errors.csv` | Report section 7 |
| Label aspects of 100 test reviews, then `python src/aspects.py --evaluate` | `data/aspect_gold.csv` | Report sections 6-7 |
| Run the user study (3-5 sellers/students), then `python src/practical_eval.py --study` | `data/user_study_responses.csv`, protocol in `docs/user_feedback.md` | Report section 8 |
| Two people label 40 reviews blind, then `python src/practical_eval.py --agreement` | `data/human_agreement_sample.csv` | Report sections 7-8 |
| Read the 50 demo reviews and fill the two `team_*` columns; check the priorities | `results/demo_verification.csv` | Report section 8.2 |
| Confirm or correct the AI's judgement of the 42 clauses changed by the aspect context rule | `results/aspect_disambiguation_changes.csv` | Report section 4.3 |
| Fill every "Final decision (team)" cell and write the reflection | `docs/ai_usage_log.md` | Report section 10 |
| Rewrite the report draft in your own words; check every claim and reference | `docs/technical_report.md` | - |
| Record the demo video | `docs/demo_script.md` | - |

## Where each rubric item is covered

| Rubric component (weight) | Evidence |
|---|---|
| NLP concepts & methodology (20 %) | Report sections 2 and 5; `src/preprocess.py`, `src/experiments.py`, `src/train_transformer.py` |
| Application & evaluation (20 %) | B0 vs. E1-E7 (`results/experiments_cv.csv`, `final_test_comparison.csv`), coordinate-descent selection + ablation, bootstrap CIs, McNemar, paired t-tests, calibration, robustness curves |
| System construction (25 %) | `app/app.py`, `src/inference.py`, `src/aspects.py`, `src/insights.py`; single-file 1.4 MB model; 45 automated tests (unit, fine-tuning crash-and-resume, headless app tests incl. upload->filter->download and the Indonesian UI) |
| Real-world evaluation (15 %) | typo/slang robustness (6 typo kinds), 22 automated edge cases, leakage audit, English/Indonesian UI, behavioural tests, confidence bands, label-noise audit, user-study protocol + SUS scoring (`docs/user_feedback.md`) |
| Technical report (10 %) | `docs/technical_report.md` (10 required sections) |
| AI usage (10 %) | `docs/ai_usage_log.md`: verification, AI mistakes found and rejected suggestions |

## Deployment notes

- Streamlit Community Cloud or Hugging Face Spaces: main file `app/app.py`, dependencies from
  `requirements.txt`. scikit-learn is pinned to 1.7.2 because the model is a pickled pipeline.
- `models/hf/`, fine-tuned transformer folders, embeddings (`*.npy`) and the CV cache are git-ignored; the
  app does not use them.
- The legacy files `models/baseline.joblib`, `mlb.joblib` and `baseline_meta.json` are needed only to
  reproduce the "previous system" row.

## Limitations

There is only one dataset and one platform. Emotion labels are subjective: happy vs. love and fear vs.
sadness are hard even to read. The aspect lexicon is hand-written and covers five aspects. Clause emotions
come from a review-level model. Negation and sarcasm are still weak. Details are in section 7 of the
report.

## References

Sutoyo, R. et al. (2022). PRDECT-ID: Indonesian product reviews dataset for emotions classification tasks.
*Data in Brief* 44, 108554. Wilie, B. et al. (2020). IndoNLU: Benchmark and resources for evaluating
Indonesian natural language understanding. *AACL-IJCNLP*.

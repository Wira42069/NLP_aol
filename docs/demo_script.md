# Demo Video Script (target 4:30, hard limit 5:00)

Story: **real problem -> language data -> NLP method -> evidence -> working app -> honest limits**.
Every number you say must be read off the screen (`results/`, the app's *Model & Evaluation* page, or
`docs/report_tables.md`) - never from memory.

## Before recording
- [ ] `streamlit run app/app.py` works; open all three pages once so the model is cached
- [ ] `data/demo_reviews.csv` ready; this review copied: *Pengiriman cepat, tapi barangnya rusak dan admin tidak ada respon sama sekali. Kesal!*
- [ ] Figures open in tabs: `results/fig_rating_emotion.png`, `results/fig_experiments.png`, `results/fig_robustness_curve.png`
- [ ] Browser zoom 110-125 %, notifications off; rehearse once with a timer (~130 words/min)

## Timeline

| Time | Screen | Narration (adapt in your own words) |
|---|---|---|
| 0:00-0:35 | `fig_rating_emotion.png` | "Small Tokopedia sellers get hundreds of reviews. A 1-star rating tells them *that* a customer is unhappy, but not *how*: in PRDECT-ID, 1-star reviews split almost evenly into anger, fear and sadness - and each needs a different response. Our dashboard tells a seller how customers feel and what about." |
| 0:35-1:20 | `fig_experiments.png` | "We used 5,246 de-duplicated PRDECT-ID reviews. Before choosing a model we ran a baseline - TF-IDF plus logistic regression - and six experimental conditions under 5-fold cross-validation: preprocessing, features, models, hyper-parameters, training size and IndoBERT embeddings. Word plus character n-grams won: character n-grams absorb Indonesian slang and typos. Surprise: text cleaning helped word features but *hurt* once character n-grams were used - our ablation caught that, so the final model reads raw text. We also fine-tuned IndoBERT on a laptop CPU: it was the most accurate, 0.667 against 0.632 on the test set, mainly on negated reviews - but the gap isn't significant on 525 reviews, it took an hour to train, and it is a hundred or more times slower and 350 times bigger. For a seller's laptop we chose the small model." (Numbers from `results/final_test_comparison.csv` / `final_significance.csv`.) |
| 1:20-2:20 | App -> **Review Inspector** with the copied review | "The overall emotion comes with a confidence band - and how often the model was right at that confidence on held-out data. Blue words pushed the prediction, orange ones pushed against it. The review is split into clauses: shipping is positive, the broken item and the silent admin are negative. One star rating could never show this." |
| 2:20-3:30 | **Seller Dashboard** -> Load demo -> Run | "What should I fix first" -> open evidence quotes -> aspect x emotion heatmap -> "Needs a human look" ("we tell the seller which predictions not to trust") -> download CSV. Optional (10 s): switch the sidebar to *Bahasa Indonesia* to show the seller-language interface. |
| 3:30-4:30 | **Model & Evaluation** page | "On the held-out test set the deployed model reaches Macro-F1 0.632 (95% CI 0.590-0.672), against 0.572 for the baseline; with injected typos it keeps 0.605. Most errors (89 %) are between emotions of the same polarity - happy vs love, fear vs sadness - and our human-agreement check shows these are hard for people too [kappa from `practical_eval.py --agreement`]. Behavioural tests show negation and sarcasm are still weak - and a negation-scope fix we tried did not help significantly." (Optional: "The transformer's gap is not significant, but a power analysis shows 525 reviews could only detect it about 44 % of the time - so it is inconclusive, not a tie.") (Numbers from `results/final_test_comparison.csv` / `error_summary.json`; check them on screen before recording.) |
| 4:30-4:55 | Closing | "Limitations: one dataset, keyword-based aspects, subjective labels. Next: seller feedback loop, and a fully fine-tuned IndoBERT on a GPU, or distilled into the small model. Thank you." |

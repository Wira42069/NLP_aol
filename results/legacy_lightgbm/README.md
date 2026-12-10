# Results of the previous system (kept for comparison)

These files were produced by the earlier deployed model - word+char TF-IDF with a one-vs-rest,
Platt-calibrated LightGBM (`src/train_baseline.py`, `models/baseline.joblib`) - before the December 2026
re-evaluation. The same model is re-scored next to the new finalists in `results/final_test_comparison.csv`
("Previous system" row).

* `report_examples_annotated_oct27.md` - the team's hand-categorised error examples of that model
  (Oct 27). Kept because it is genuine human annotation; the new model's errors are in `results/errors.csv`.
* `errors_sample.csv` - the unlabelled error sample of that model (an identical "errors backup.csv" copy was
  removed; it is still in git history).

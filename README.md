# Evaluation and Decision Tree — Mini-Lab

## Contents
- `src/decision_tree_lab.py`: complete independent task using `load_wine`.
- `walkthrough/reproduce_walkthrough.py`: separate walkthrough-style reproduction (Gini tree, prediction, confusion matrix, report, readable rules).
- `outputs/`: captured execution output, grid-search table, selected tree rules and metrics JSON.

## Requirements and execution
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python walkthrough/reproduce_walkthrough.py
python src/decision_tree_lab.py
```

## Data provenance
The independent task uses `load_wine`, a built-in dataset distributed with scikit-learn (178 observations, 13 numeric features, 3 wine classes). No external download is required. The walkthrough reproduction uses the same built-in data because the Sheet 3 sample file/code was not attached or present in the accessible files; replace it with the exact Sheet 3 inputs if your instructor supplied a separate example.

## Method
A stratified 60% training / 20% development / 20% held-out test split is made with fixed seed 42. Five-fold `StratifiedKFold` cross-validation on the training partition compares depths 1, 3 and 5. A small grid searches `max_depth` in `{1,2,3,4,5,None}` and `min_samples_leaf` in `{1,2,4,6}`, selecting by mean macro F1 on training folds. Development metrics are reported as a validation check. The selected estimator is evaluated on the test set only after tuning is complete. Features are left unscaled because decision trees split on feature thresholds and do not require standardization.

## Why the test set is not for tuning
Repeatedly selecting hyperparameters based on test results leaks information from the test set into model development. The resulting score becomes optimistically biased and no longer provides an independent estimate of generalization. Use training-fold CV for selection, development data for validation, and the test set once for final reporting.

## Outputs and observations
See `outputs/run_output.txt` for the actual captured run, `grid_search_results.csv` for candidate results, `metrics.json` for final metrics, and `selected_tree_rules.txt` for interpretable rules. Typical observations to discuss after running:
1. A depth-1 tree is simple but may underfit; an unrestricted tree can memorize training examples and show a larger train/development gap.
2. Macro F1 weights all three classes equally, so it is useful even if class counts differ slightly.
3. Any off-diagonal confusion-matrix cell is a class error; inspect the actual/predicted pair in the captured output.

## Boundary tests
The script checks an empty prediction batch (expected clear `ValueError`), one sample, duplicate samples, and negative-valued numeric features. Re-run the full script after changes to ensure previous checks still pass.

## Dependencies
- Python 3.10+
- NumPy
- pandas
- scikit-learn

No additional data files or external services are needed.

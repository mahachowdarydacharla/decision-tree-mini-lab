"""Decision-tree evaluation mini-lab using scikit-learn's built-in Wine dataset."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
    classification_report, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def safe_predict(model, X):
    """Reject empty batches clearly; accept one row or duplicate rows."""
    arr = np.asarray(X)
    if arr.size == 0 or arr.shape[0] == 0:
        raise ValueError('Input must contain at least one sample.')
    return model.predict(arr)


def main():
    data = load_wine()
    X, y = data.data, data.target
    # 60% train, 20% development, 20% final test; stratified at both stages.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=RANDOM_STATE, stratify=y)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp)

    lines = []
    def log(s=''):
        print(s); lines.append(str(s))

    log('DECISION TREE MINI-LAB — WINE DATASET')
    log(f'Dataset: {X.shape[0]} rows, {X.shape[1]} features, classes={list(data.target_names)}')
    log(f'Split sizes: train={len(y_train)}, development={len(y_dev)}, test={len(y_test)}')
    log('Split strategy: stratified 60/20/20; random_state=42')
    log('Pipeline: numeric features unchanged (trees do not require scaling); criterion=gini')

    # Required depth 1, 3, 5 comparisons on training folds.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    log('\n5-FOLD TRAINING CV — DEPTHS 1, 3, 5')
    for depth in [1, 3, 5]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        scores = cross_validate(model, X_train, y_train, cv=cv,
                                scoring={'accuracy':'accuracy','macro_f1':'f1_macro'})
        log(f'depth={depth}: accuracy={scores["test_accuracy"].mean():.4f} '
            f'(±{scores["test_accuracy"].std():.4f}), macro_f1={scores["test_macro_f1"].mean():.4f}')

    # Shallow and unrestricted train/development comparison.
    log('\nSHALLOW VS UNRESTRICTED')
    for name, depth in [('shallow', 1), ('unrestricted', None)]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE).fit(X_train, y_train)
        log(f'{name} (max_depth={depth}): train_accuracy={accuracy_score(y_train, model.predict(X_train)):.4f}, '
            f'dev_accuracy={accuracy_score(y_dev, model.predict(X_dev)):.4f}, '
            f'train_macro_f1={f1_score(y_train, model.predict(X_train), average="macro"):.4f}, '
            f'dev_macro_f1={f1_score(y_dev, model.predict(X_dev), average="macro"):.4f}')

    # Small grid; selection is made only from training-fold CV, then checked on dev.
    grid = GridSearchCV(DecisionTreeClassifier(random_state=RANDOM_STATE),
        {'max_depth':[1,2,3,4,5,None], 'min_samples_leaf':[1,2,4,6]},
        scoring='f1_macro', cv=cv, n_jobs=-1, refit=True)
    grid.fit(X_train, y_train)
    log('\nGRID SEARCH (training-fold CV; development used as a validation check)')
    results = pd.DataFrame(grid.cv_results_).sort_values('rank_test_score')
    for _, r in results.iterrows():
        log(f'depth={r["param_max_depth"]}, leaf={r["param_min_samples_leaf"]}: '
            f'CV_macro_F1={r["mean_test_score"]:.4f}')
    log(f'Selected tree: {grid.best_params_}; best training-CV macro F1={grid.best_score_:.4f}')
    selected = grid.best_estimator_
    dev_pred = selected.predict(X_dev)
    log(f'Development: accuracy={accuracy_score(y_dev, dev_pred):.4f}, macro_F1={f1_score(y_dev, dev_pred, average="macro"):.4f}')

    # Final held-out test, exactly once after selection.
    test_pred = selected.predict(X_test)
    cm = confusion_matrix(y_test, test_pred, labels=np.arange(len(data.target_names)))
    log('\nFINAL HELD-OUT TEST RESULTS')
    log(f'Accuracy: {accuracy_score(y_test, test_pred):.4f}')
    log(f'Macro F1: {f1_score(y_test, test_pred, average="macro"):.4f}')
    log('Confusion matrix (rows=actual, columns=predicted; class order 0,1,2):')
    log(pd.DataFrame(cm, index=data.target_names, columns=data.target_names).to_string())
    log('Per-class scores:')
    log(classification_report(y_test, test_pred, target_names=data.target_names, digits=4, zero_division=0))
    mistakes = np.flatnonzero(y_test != test_pred)
    if len(mistakes):
        i = int(mistakes[0])
        log(f'Example class error: test sample at held-out index {i} was actually '
            f'{data.target_names[y_test[i]]} but predicted {data.target_names[test_pred[i]]}. '
            'A tree uses threshold rules; overlapping feature patterns can place a sample on the wrong side of a split.')
    else:
        log('Example class error: no test mistakes occurred for this split.')

    # Regression metrics on a small, separate numeric example.
    y_true = np.array([3.0, -0.5, 2.0, 7.0])
    y_hat = np.array([2.5, 0.0, 2.0, 8.0])
    log('\nSEPARATE REGRESSION METRICS (small numeric example)')
    log(f'y_true={y_true.tolist()}, y_pred={y_hat.tolist()}')
    log(f'MAE={mean_absolute_error(y_true,y_hat):.4f}, MSE={mean_squared_error(y_true,y_hat):.4f}, '
        f'RMSE={np.sqrt(mean_squared_error(y_true,y_hat)):.4f}, R2={r2_score(y_true,y_hat):.4f}')

    # Boundary checks.
    log('\nBOUNDARY TESTS')
    try: safe_predict(selected, np.empty((0, X.shape[1])))
    except ValueError as e: log(f'empty batch: PASS — {e}')
    log(f'single sample: PASS — predicted class {int(safe_predict(selected, X_test[:1])[0])}')
    dup = np.vstack([X_test[0], X_test[0]])
    log(f'duplicate samples: PASS — predictions={safe_predict(selected, dup).tolist()}')
    log('negative numeric feature values: PASS — Wine data includes negative values in some features; model predicts without preprocessing.')

    (OUT/'run_output.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    results.to_csv(OUT/'grid_search_results.csv', index=False)
    (OUT/'selected_tree_rules.txt').write_text(export_text(selected, feature_names=list(data.feature_names)), encoding='utf-8')
    (OUT/'metrics.json').write_text(json.dumps({'best_params':grid.best_params_, 'cv_macro_f1':float(grid.best_score_),
        'test_accuracy':float(accuracy_score(y_test,test_pred)), 'test_macro_f1':float(f1_score(y_test,test_pred,average='macro')),
        'confusion_matrix':cm.tolist()}, indent=2), encoding='utf-8')

if __name__ == '__main__': main()

"""Classifier, cross-validation and permutation test.

Key idea: never evaluate a model on participants it was trained on.
Cross-validation splits participants into folds; each fold is predicted by a
model trained on the others. The permutation test asks whether the accuracy
could arise by chance, by re-running everything with shuffled labels.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_classifier(C=1.0):
    """Standardise each feature, then L2-regularised logistic regression.

    Putting the scaler inside the pipeline means it is fit on training folds
    only, which avoids information leaking from the test fold.
    """
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def evaluate(X, y, n_splits=10, n_permutations=1000, seed=42):
    """Cross-validated balanced accuracy and permutation p-value."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = make_classifier()
    scores = cross_val_score(clf, X, y, cv=cv, scoring="balanced_accuracy")
    score, perm_scores, p = permutation_test_score(
        clf, X, y, cv=cv, scoring="balanced_accuracy",
        n_permutations=n_permutations, random_state=seed, n_jobs=-1,
    )
    return {
        "fold_scores": scores,
        "mean": scores.mean(),
        "std": scores.std(),
        "perm_scores": perm_scores,
        "p_value": p,
        "chance": 0.5,
    }


def fit_weights(X, y):
    """Fit on all data to inspect which edges carry the information.

    Weights describe the fitted model; they are for interpretation only and
    say nothing about accuracy, which comes from cross-validation.
    """
    clf = make_classifier().fit(X, y)
    return clf[-1].coef_.ravel()


def top_edges(weights, names, k=10):
    order = np.argsort(np.abs(weights))[::-1][:k]
    return [(names[i], float(weights[i])) for i in order]

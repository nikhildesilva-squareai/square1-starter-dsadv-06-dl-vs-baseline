"""
The baseline, done right: a TUNED gradient-boosting classifier.

This is the model class that usually wins on tabular data. Build it as
carefully as the neural net — sensible hyperparameter search, proper
categorical handling, no leakage. Wrap preprocessing + estimator in a single
fitted object so the same transform is applied to train and test.

Tests define the contract.
"""
from __future__ import annotations

import pandas as pd


def baseline_model(X: pd.DataFrame, y) -> object:
    """Fit and return a tuned gradient-boosting classifier.

    TODO:
      - build a leak-free preprocessing + model Pipeline (impute missing
        `distance_km`, encode the categorical columns)
      - use a gradient-boosting estimator (HistGradientBoosting / XGBoost /
        LightGBM) and tune key hyperparameters (learning rate, depth/leaves,
        n_estimators) with cross-validation
      - fit on (X, y) and return the fitted object

    The returned object MUST expose `predict` and `predict_proba` so the
    comparison can score it on the held-out set.
    """
    raise NotImplementedError("Implement baseline_model")

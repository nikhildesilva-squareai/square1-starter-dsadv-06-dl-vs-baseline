"""
A fair fight: score BOTH models on the SAME held-out set with the SAME metrics.

The whole project hinges on this being even-handed. Same X_test / y_test, same
metric definitions, no per-model thresholds tuned on the test set. Report cost
(training time, model size) alongside the scores so the recommendation can
weigh accuracy against complexity.

Tests define the contract.
"""
from __future__ import annotations

import pandas as pd


def compare(baseline, neural, X_test: pd.DataFrame, y_test) -> pd.DataFrame:
    """Evaluate both fitted models on the identical held-out set.

    TODO:
      - for each model, get predictions and predicted probabilities on
        X_test (the SAME rows for both — no separate splits)
      - compute the SAME metrics for both: accuracy, f1, roc_auc
      - return a tidy DataFrame with one row per model and one column per
        metric (index or a 'model' column naming "baseline" / "neural")

    Keep it symmetric: whatever you do to one model, do to the other.
    """
    raise NotImplementedError("Implement compare")

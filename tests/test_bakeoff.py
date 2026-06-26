"""Contract tests — fail against the starter stubs; make them pass.

These define the bake-off contract: both contenders must fit and expose
probabilities, and `compare` must score them on the SAME data with the SAME
metrics. Tiny in-test data keeps them fast and framework-agnostic.
"""
import numpy as np
import pandas as pd

from bakeoff import baseline_model, neural_model, compare


def _toy(n=300):
    """A tiny, learnable late-delivery-like frame (mixed num + categorical)."""
    rng = np.random.default_rng(0)
    distance = rng.uniform(5, 800, n)
    weather = rng.choice(["clear", "storm"], n)
    # storms + long distances => late; trivially learnable signal
    logit = (distance - 400) / 150 + (weather == "storm") * 1.5
    y = (1 / (1 + np.exp(-logit)) > rng.uniform(0, 1, n)).astype(int)
    X = pd.DataFrame(
        {
            "distance_km": distance.round(1),
            "service_level": rng.choice(["standard", "express", "economy"], n),
            "weather": weather,
            "route_hops": rng.integers(1, 6, n),
        }
    )
    return X, pd.Series(y, name="late_delivery")


def test_baseline_model_fits_and_predicts_proba():
    X, y = _toy()
    model = baseline_model(X, y)
    proba = model.predict_proba(X)
    assert np.asarray(proba).shape[0] == len(X)


def test_neural_model_fits_and_predicts_proba():
    X, y = _toy()
    model = neural_model(X, y)
    proba = model.predict_proba(X)
    assert np.asarray(proba).shape[0] == len(X)


def test_compare_same_split_returns_metric_table():
    X, y = _toy()
    baseline = baseline_model(X, y)
    neural = neural_model(X, y)
    table = compare(baseline, neural, X, y)
    assert isinstance(table, pd.DataFrame)
    assert len(table) == 2  # one row per model
    cols = {c.lower() for c in table.columns}
    assert {"accuracy", "f1", "roc_auc"} <= cols

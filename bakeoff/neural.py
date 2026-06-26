"""
The deep-learning contender: a SMALL neural network.

Give it a fair shot — scale the numerics, encode the categoricals, use early
stopping, and do a real (not token) tuning pass over width/depth/dropout/
learning rate. Import your DL framework *inside* this function so the rest of
the package (and the contract tests) don't require TensorFlow/PyTorch to load.

Tests define the contract.
"""
from __future__ import annotations

import pandas as pd


def neural_model(X: pd.DataFrame, y) -> object:
    """Build, tune, and fit a small neural network; return the fitted model.

    TODO:
      - preprocess: impute missing `distance_km`, scale numerics, encode
        categoricals (one-hot or learned embeddings)
      - define a small MLP (Keras/TF or PyTorch) with dropout/regularisation
      - train with a validation split + early stopping; tune a few
        hyperparameters
      - return an object exposing `predict` and `predict_proba` (wrap the raw
        framework model if needed) so the comparison can score it identically
        to the baseline
    """
    raise NotImplementedError("Implement neural_model")

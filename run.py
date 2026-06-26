"""
End-to-end bake-off:  python run.py

Loads the shipped tabular dataset, makes ONE train/test split (fixed seed),
trains both contenders on the SAME training data, and prints a single
comparison table on the SAME held-out set. This table is the basis for your
VERDICT.md.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from bakeoff import baseline_model, neural_model, compare

DATA = "data/tabular.csv"
TARGET = "late_delivery"
DROP = ["shipment_id"]


def main() -> None:
    df = pd.read_csv(DATA)
    y = df[TARGET]
    X = df.drop(columns=[TARGET, *DROP])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    baseline = baseline_model(X_train, y_train)
    neural = neural_model(X_train, y_train)

    table = compare(baseline, neural, X_test, y_test)
    print("\nBake-off — same split, same metrics:\n")
    print(table.to_string(index=False))
    print(
        "\nNow write VERDICT.md: which model would you ship, and why? "
        "Weigh accuracy against complexity, latency, and maintainability."
    )


if __name__ == "__main__":
    main()

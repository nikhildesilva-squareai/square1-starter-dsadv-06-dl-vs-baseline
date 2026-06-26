# Deep Learning vs the Honest Baseline — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Advanced Data Science · Project 6.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) — the same standardized, 100% synthetic, Square 1-owned dataset every learner uses (no third-party or personal data). You can also download it as a single zip from the project page on Square 1.

🚀 **Start here.** Implement the function stubs (they `raise NotImplementedError`) until the contract tests pass, then build out the full solution described in the project brief. Nova reviews your code + git history.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# DL vs. a Strong Baseline — starter

Starter for Square 1 AI **Advanced Data Science · Project 6**. Run the *fair fight*: a tuned gradient-boosting baseline against a small neural net, on the **same split**, and write the honest recommendation.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
> The deep-learning side uses **Keras / TensorFlow** (`requirements.txt`). If you'd rather use PyTorch, swap it in — the contract is the function signatures, not the framework.

## Get the data
Download `tabular.csv` from your project page (Resources → Dataset) into `data/`. This is the **tabular** variant of the project.

## Your task
Three tests define the contract — they fail until you implement the stubs in `bakeoff/`:
```bash
pytest -q
python run.py
```
Implement:
- `bakeoff.baseline.baseline_model(X, y)` — a **tuned gradient-boosting** classifier (e.g. `HistGradientBoostingClassifier`, XGBoost, or LightGBM) wrapped so preprocessing never leaks across the split.
- `bakeoff.neural.neural_model(X, y)` — a **small neural net** (Keras/TF or PyTorch) with scaling/encoding, early stopping, and a real (not token) tuning pass.
- `bakeoff.compare.compare(baseline, neural, X_test, y_test)` — evaluate **both** on the *same* held-out set with the *same* metrics (accuracy, F1, ROC-AUC) and return one comparison table; also surface training time and model size so cost is part of the call.

`run.py` wires it together from the shipped split, prints the comparison table, and is the basis for your `VERDICT.md`.

## The point
On tabular data like this, a well-tuned baseline often matches or beats a small neural net. **That is the lesson, not a failure.** A fair comparison and a defensible recommendation — even an unfashionable one — beat a flashy model. Full brief, rubric, and references are on your Square 1 project page. MIT licensed.

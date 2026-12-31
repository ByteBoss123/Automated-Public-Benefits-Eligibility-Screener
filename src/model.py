"""Train one calibrated classifier per benefits program.

    python data/generate_dataset.py
    python src/model.py

Split: 60% train, 20% validation (decision thresholds only), 20% test (reported once).
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.features import FeaturePipeline  # noqa: E402

PROGRAMS = ["SNAP", "Medicaid", "Section8_Housing", "TANF", "LIHEAP"]


class PerProgramEnsemble:
    def __init__(self):
        self.models, self.thresholds = {}, {}

    def fit(self, X, y):
        for p in PROGRAMS:
            base = GradientBoostingClassifier(n_estimators=100, max_depth=3, subsample=0.8,
                                              max_features="sqrt", random_state=42)
            self.models[p] = CalibratedClassifierCV(base, method="isotonic", cv=3).fit(X, y[p])
            self.thresholds[p] = 0.5
        return self

    def tune(self, X, y):
        """Pick the threshold with the best F1 on validation data."""
        proba = self.predict_proba(X)
        for p in PROGRAMS:
            grid = np.arange(0.10, 0.91, 0.02)
            self.thresholds[p] = round(float(max(grid, key=lambda t: f1_score(y[p], proba[p] >= t, zero_division=0))), 2)
        return self

    def predict_proba(self, X):
        return {p: self.models[p].predict_proba(X)[:, 1] for p in PROGRAMS}

    def predict(self, X):
        proba = self.predict_proba(X)
        return pd.DataFrame({p: (proba[p] >= self.thresholds[p]).astype(int) for p in PROGRAMS})


def evaluate(model, X, y):
    proba, pred, out = model.predict_proba(X), model.predict(X), {}
    for p in PROGRAMS:
        out[p] = {"roc_auc": roc_auc_score(y[p], proba[p]), "avg_precision": average_precision_score(y[p], proba[p]),
                  "f1": f1_score(y[p], pred[p]), "precision": precision_score(y[p], pred[p], zero_division=0),
                  "recall": recall_score(y[p], pred[p]), "threshold": model.thresholds[p]}
        out[p] = {k: round(float(v), 4) for k, v in out[p].items()} | {"support": int(y[p].sum())}
    return out


def main():
    df = pd.read_csv(ROOT / "data/intake_dataset.csv")
    train, rest = train_test_split(df, test_size=0.4, random_state=42)
    val, test = train_test_split(rest, test_size=0.5, random_state=42)
    pipeline = FeaturePipeline().fit(train["text"])
    model = PerProgramEnsemble().fit(pipeline.transform(train["text"]), train)
    model.tune(pipeline.transform(val["text"]), val)
    metrics = evaluate(model, pipeline.transform(test["text"]), test)

    (ROOT / "models").mkdir(exist_ok=True)
    pickle.dump(model, open(ROOT / "models/benefit_classifier.pkl", "wb"))
    pickle.dump(pipeline, open(ROOT / "models/feature_pipeline.pkl", "wb"))
    (ROOT / "models/metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(pd.DataFrame(metrics).T.to_string())
    print("macro", {k: round(np.mean([m[k] for m in metrics.values()]), 3) for k in ("roc_auc", "f1")})


if __name__ == "__main__":
    # Import through the package so pickles refer to src.model, not __main__.
    from src.model import main as run
    run()

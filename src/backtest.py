"""Autonomous model selection with honest walk-forward backtesting.

The user never has to choose a model. The process:
  1. Train several candidate models on the EARLY part of history.
  2. Backtest on the LATER part (strictly out-of-sample - no look-ahead).
  3. Rank by the metric that matters: hit-rate of the levels the model
     would actually have selected (top-2 per side per day), with AUC as
     tie-breaker.
  4. Keep the best performer; log every model's result so the whole
     selection journey is auditable.

The final result is stored in data/models/ and reused on every run.
"""

from __future__ import annotations

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS
from .storage import MODEL_DIR, ensure_dirs

MODEL_FILE = "best_model.joblib"
METRICS_FILE = "model_metrics.json"

# Models tried, in order. Tree ensembles handle the mixed/nonlinear
# pattern features best; linear & NB models act as baselines.
CANDIDATE_MODELS: list[tuple[str, callable]] = [
    ("LogisticRegression", lambda: Pipeline(
        [("scaler", StandardScaler()),
         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])),
    ("GaussianNB", lambda: Pipeline(
        [("scaler", StandardScaler()), ("clf", GaussianNB())])),
    ("AdaBoost", lambda: AdaBoostClassifier(n_estimators=200, random_state=42)),
    ("RandomForest", lambda: RandomForestClassifier(
        n_estimators=400, max_depth=6, min_samples_leaf=10,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1)),
    ("GradientBoosting", lambda: GradientBoostingClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)),
    ("HistGradientBoosting", lambda: HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, random_state=42)),
]


def top_k_hit_rate(dataset: pd.DataFrame, proba: np.ndarray, k: int = 2) -> float:
    """Per-day hit rate of the k highest-probability candidates of each side.

    This mirrors exactly how the app picks levels for the next session, so
    the number the user sees is the number that would have mattered.
    """
    df = dataset.copy()
    df["proba"] = proba
    hits, days = 0, 0
    for _, day in df.groupby("date"):
        for side in ("SUPPORT", "RESISTANCE"):
            sub = day[day["side"] == side].nlargest(k, "proba")
            if len(sub) == 0:
                continue
            days += 1
            hits += int(sub["label"].max())  # at least one of the k held
    return hits / days if days else 0.0


def backtest_model(dataset: pd.DataFrame, name: str,
                   train_frac: float = 0.6) -> dict:
    """Time-ordered split: train on the past, test on the future."""
    dates = sorted(dataset["date"].unique())
    if len(dates) < 10:
        raise ValueError("Not enough history to backtest (need >= 10 days).")
    split = dates[int(len(dates) * train_frac)]
    train = dataset[dataset["date"] < split]
    test = dataset[dataset["date"] >= split]
    if test["label"].nunique() < 2 or train["label"].nunique() < 2:
        raise ValueError("Backtest labels are one-sided; more history needed.")

    model = dict(CANDIDATE_MODELS)[name]()
    model.fit(train[FEATURE_COLUMNS], train["label"])
    proba = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]

    auc = roc_auc_score(test["label"], proba)
    hit2 = top_k_hit_rate(test, proba, k=2)
    base = float(test["label"].mean())
    return {
        "model": name,
        "train_days": int(train["date"].nunique()),
        "test_days": int(test["date"].nunique()),
        "test_window": f"{split} .. {dates[-1]}",
        "auc": round(float(auc), 4),
        "top2_hit_rate": round(float(hit2), 4),
        "random_baseline": round(base, 4),
        # ranking score: mainly the real hit-rate, AUC breaks ties
        "score": round(0.75 * hit2 + 0.25 * auc, 4),
    }


def select_best_model(dataset: pd.DataFrame, train_frac: float = 0.6) -> dict:
    """Run the full autonomous model-selection loop.

    Starts with the first (baseline) model, evaluates it, then keeps trying
    progressively stronger models, comparing out-of-sample backtest
    performance until every candidate has been measured and the best one
    is identified and retrained on all data.
    """
    ensure_dirs()
    results, errors = [], {}
    for name, _ in CANDIDATE_MODELS:
        try:
            results.append(backtest_model(dataset, name, train_frac))
        except Exception as exc:  # keep the loop going, record the failure
            errors[name] = str(exc)
    if not results:
        raise RuntimeError(
            "No model could be evaluated: " + json.dumps(errors, indent=2)
        )
    ranked = sorted(results, key=lambda r: (r["score"], r["auc"]), reverse=True)
    best_name = ranked[0]["model"]

    # retrain the winner on ALL history for final use
    best = dict(CANDIDATE_MODELS)[best_name]()
    best.fit(dataset[FEATURE_COLUMNS], dataset["label"])

    bundle = {
        "model": best,
        "model_name": best_name,
        "features": FEATURE_COLUMNS,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "training_days": int(dataset["date"].nunique()),
        "samples": len(dataset),
    }
    joblib.dump(bundle, MODEL_DIR / MODEL_FILE)

    summary = {
        "best_model": best_name,
        "selection": ranked,
        "errors": errors,
        "trained_at": bundle["trained_at"],
        "note": ("Models ranked by 0.75*top2_hit_rate + 0.25*AUC on a "
                 "strictly out-of-sample time-ordered backtest."),
    }
    (MODEL_DIR / METRICS_FILE).write_text(json.dumps(summary, indent=2))
    return summary


def load_model() -> dict | None:
    ensure_dirs()
    p = MODEL_DIR / MODEL_FILE
    if not p.exists():
        return None
    return joblib.load(p)


def load_metrics() -> dict | None:
    ensure_dirs()
    p = MODEL_DIR / METRICS_FILE
    if p.exists():
        return json.loads(p.read_text())
    return None


def predict_levels(candidates, model_bundle) -> list:
    """Attach model probabilities to today's candidates."""
    import pandas as pd

    if not candidates:
        return []
    X = pd.DataFrame([c.features for c in candidates])[model_bundle["features"]]
    proba = model_bundle["model"].predict_proba(X)[:, 1]
    for c, p in zip(candidates, proba, strict=False):
        c.features["probability"] = round(float(p), 4)
    return candidates

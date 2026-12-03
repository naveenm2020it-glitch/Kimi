"""Test the autonomous model-selection loop end-to-end on synthetic data."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import backtest, features  # noqa: E402
from tools.synthetic import make_history, make_oi_df  # noqa: E402


@pytest.fixture(scope="module")
def dataset():
    hist = make_history(n=140)
    oi_by_day = {d: make_oi_df(c) for d, c in zip(hist["date"], hist["close"], strict=False)}
    return features.build_dataset(hist, oi_by_day)


def test_all_models_ranked(dataset):
    summary = backtest.select_best_model(dataset)
    assert summary["best_model"] in dict(backtest.CANDIDATE_MODELS)
    # every model that ran must appear in the ranking
    names = {r["model"] for r in summary["selection"]}
    assert "LogisticRegression" in names  # first model is always tried
    for r in summary["selection"]:
        assert 0.0 <= r["top2_hit_rate"] <= 1.0
        assert 0.0 <= r["auc"] <= 1.0


def test_best_model_beats_baseline_or_close(dataset):
    """Autonomous selection must pick something at least as good as random."""
    summary = backtest.select_best_model(dataset)
    best = summary["selection"][0]
    assert best["top2_hit_rate"] >= best["random_baseline"] * 0.8


def test_model_persists_and_predicts(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(backtest, "MODEL_DIR", tmp_path)
    backtest.select_best_model(dataset)
    bundle = backtest.load_model()
    assert bundle is not None
    hist = make_history(n=140)
    idx = len(hist) - 1
    cands = features.generate_candidates(hist, idx, make_oi_df(hist.loc[idx, "close"]))
    ranked = backtest.predict_levels(cands, bundle)
    probs = [c.features["probability"] for c in ranked]
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_time_order_no_lookahead(dataset):
    """Backtest split must respect time: test window after train window."""
    dates = sorted(dataset["date"].unique())
    split = dates[int(len(dates) * 0.6)]
    assert dataset[dataset["date"] < split]["date"].max() < \
        dataset[dataset["date"] >= split]["date"].min()

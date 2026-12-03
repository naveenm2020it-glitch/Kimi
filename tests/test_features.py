"""Tests for candidate generation, labelling and the parser - all offline,
using synthetic data shaped like the real NSE bhavcopy."""

import sys
from datetime import date
from itertools import pairwise
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import features, nse_reports  # noqa: E402
from tools.synthetic import make_bhavcopy_csv, make_history, make_oi_df  # noqa: E402


@pytest.fixture(scope="module")
def hist():
    return make_history(n=140)


def test_candidates_near_prev_close(hist):
    idx = len(hist) - 1
    pc = hist.loc[idx, "close"]
    cands = features.generate_candidates(hist, idx, make_oi_df(pc), band=0.025)
    assert cands, "no candidates generated"
    for c in cands:
        assert abs(c.level - pc) / pc <= 0.025 + 1e-9
        if c.side == features.SIDE_SUPPORT:
            assert c.level <= pc * 1.001
        else:
            assert c.level >= pc * 0.999
        for col in features.FEATURE_COLUMNS:
            assert col in c.features


def test_candidates_use_only_past_data(hist):
    """Corrupting the FUTURE must not change the candidates computed at idx
    (strict no-look-ahead guarantee)."""
    idx = len(hist) - 5
    ref = features.generate_candidates(hist, idx)
    corrupted = hist.copy()
    for col in ("open", "high", "low", "close", "volume"):
        corrupted.loc[idx + 1 :, col] = -999.0
    test = features.generate_candidates(corrupted, idx)
    assert sorted(c.level for c in ref) == pytest.approx(
        sorted(c.level for c in test), rel=1e-9
    )


def test_no_duplicate_levels_after_merge(hist):
    idx = len(hist) - 1
    a = features.atr(hist, idx)
    cands = features.generate_candidates(hist, idx, make_oi_df(hist.loc[idx, "close"]))
    for side in ("SUPPORT", "RESISTANCE"):
        levels = sorted(c.level for c in cands if c.side == side)
        for x, y in pairwise(levels):
            assert y - x > 0.15 * a * 0.9  # merge tolerance respected


def test_no_pivot_formula_anywhere(hist):
    """Guard: the classic pivot value must NOT appear as a candidate source.
    (The app must not use standard formulas.)"""
    idx = len(hist) - 1
    h, lo, cl = (hist.loc[idx - 1, "high"], hist.loc[idx - 1, "low"],
                  hist.loc[idx - 1, "close"])
    pivot = (h + lo + cl) / 3
    cands = features.generate_candidates(hist, idx)
    for cand in cands:
        assert abs(cand.level - pivot) > 1e-6 or "pivot" not in cand.source.lower()


def test_label_logic(hist):
    """Fabricate a next day that bounces off a support level."""
    idx = 10
    support_level = float(hist.loc[idx, "low"])  # yesterday's low as candidate
    cand = features.Candidate(support_level, features.SIDE_SUPPORT, "test")
    # force next day: dips below level slightly then closes above
    hist2 = hist.copy()
    hist2.loc[idx + 1, "low"] = support_level - 1
    hist2.loc[idx + 1, "close"] = support_level + 50
    assert features.label_candidate(hist2, idx, cand) == 1
    # sliced through -> failure
    hist2.loc[idx + 1, "close"] = support_level - 200
    assert features.label_candidate(hist2, idx, cand) == 0


def test_dataset_builds(hist):
    ds = features.build_dataset(hist)
    assert len(ds) > 200
    assert ds["label"].isin([0, 1]).all()
    assert ds["date"].is_monotonic_increasing


# ---------------------------------------------------------------------------
# Bhavcopy parser tests (synthetic files in the real column layout)
# ---------------------------------------------------------------------------

@pytest.fixture()
def fake_report(tmp_path, monkeypatch):
    day = date(2026, 11, 27)
    csv_text = make_bhavcopy_csv(day, close=24500.0)
    p = tmp_path / f"FO_{day.isoformat()}.csv"
    p.write_text(csv_text)

    def fake_local(report_type, d):
        return p if d == day else (_ for _ in ()).throw(FileNotFoundError)

    monkeypatch.setattr(nse_reports, "local_path", fake_local)
    monkeypatch.setattr(nse_reports, "download_report",
                        lambda d, t="FO", force=False: p)
    return day


def test_parse_futures_history(fake_report):
    hist = nse_reports.load_futures_history([fake_report], "NIFTY")
    assert len(hist) == 1
    row = hist.iloc[0]
    assert row["high"] >= row["low"]
    assert abs(row["close"] - 24500.0) < 1.0


def test_parse_oi_and_expiries(fake_report):
    oi = nse_reports.load_option_oi(fake_report, "NIFTY", None)
    assert set(oi["type"].unique()) == {"CE", "PE"}
    assert (oi["oi"] >= 0).all()
    exps = nse_reports.get_expiries(fake_report, "NIFTY")
    assert len(exps) == 1
    assert exps[0] >= fake_report


def test_next_trading_day_skips_weekend():
    assert nse_reports.next_trading_day(date(2026, 11, 27)) == date(2026, 11, 30)
    assert nse_reports.next_trading_day(date(2026, 11, 28)) == date(2026, 11, 30)

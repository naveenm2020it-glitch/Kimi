"""Report generation + storage/delete management tests."""

import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import features, report, storage  # noqa: E402
from tools.synthetic import make_history, make_oi_df  # noqa: E402


def _fake_candidates(hist):
    idx = len(hist) - 1
    cands = features.generate_candidates(hist, idx, make_oi_df(hist.loc[idx, "close"]))
    for i, c in enumerate(cands):
        c.features["probability"] = 0.9 - i * 0.05
    return cands


def test_levels_table_two_each_side():
    hist = make_history()
    table = report.levels_table(_fake_candidates(hist), top_n=2)
    assert len(table) <= 4
    assert set(table["Side"]) <= {"SUPPORT", "RESISTANCE"}
    assert table["Probability (%)"].between(0, 100).all()


def test_html_report_and_save(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "REPORT_DIR", tmp_path)
    hist = make_history()
    cands = _fake_candidates(hist)
    table = report.levels_table(cands, top_n=2)
    html = report.build_report(table, "NIFTY", date(2026, 11, 26),
                               date(2026, 11, 27), date(2026, 12, 1),
                               float(hist.iloc[-1]["close"]),
                               {"best_model": "RandomForest", "selection": []})
    assert "SUPPORT" in html and "RESISTANCE" in html
    paths = report.save_reports(table, html, "NIFTY", date(2026, 11, 27))
    for rel in paths.values():
        assert (storage.PROJECT_ROOT / rel).exists() or (tmp_path / Path(rel).name).exists()


def test_delete_only_managed_files(tmp_path, monkeypatch):
    d = tmp_path / "downloads"
    r = tmp_path / "reports"
    d.mkdir()
    r.mkdir()
    (d / "FO_2026-11-27.csv").write_text("x")
    (r / "SR.html").write_text("x")
    monkeypatch.setattr(storage, "DOWNLOAD_DIR", d)
    monkeypatch.setattr(storage, "REPORT_DIR", r)
    monkeypatch.setattr(storage, "PROJECT_ROOT", tmp_path)

    files = storage.list_files()
    assert len(files) == 2
    storage.delete_file("downloads/FO_2026-11-27.csv")
    assert len(storage.list_files()) == 1
    with pytest.raises(ValueError):
        storage.delete_file("../escape.txt")
    with pytest.raises(ValueError):
        storage.delete_file("models/best_model.joblib")

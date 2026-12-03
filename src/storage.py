"""Local storage management for downloaded NSE reports and generated reports.

All files live inside the project folder so the user always knows where
their data is, and can delete anything at any time from the app UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOWNLOAD_DIR = PROJECT_ROOT / "data" / "downloads"
MODEL_DIR = PROJECT_ROOT / "data" / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

DATA_SUBDIRS = ("data/downloads", "data/models", "reports")


@dataclass
class StoredFile:
    """A file visible to the user for download/delete management."""

    name: str          # file name
    rel_path: str      # path relative to project root, e.g. data/downloads/FO_20241202.csv
    size_kb: float
    modified: str      # human readable timestamp
    kind: str          # "nse_report" or "analysis_report"


def ensure_dirs() -> None:
    for d in (DOWNLOAD_DIR, MODEL_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _safe_child(folder: Path, name: str) -> Path:
    """Return folder/name, refusing anything that escapes the folder."""
    p = (folder / name).resolve()
    if p.parent != folder.resolve():
        raise ValueError(f"Invalid file name: {name!r}")
    return p


def list_files() -> list[StoredFile]:
    """List every stored file the user may inspect or delete."""
    ensure_dirs()
    out: list[StoredFile] = []
    for folder, kind in ((DOWNLOAD_DIR, "nse_report"), (REPORT_DIR, "analysis_report")):
        for p in sorted(folder.iterdir()):
            if p.is_file():
                stat = p.stat()
                out.append(
                    StoredFile(
                        name=p.name,
                        rel_path=str(p.relative_to(PROJECT_ROOT)),
                        size_kb=round(stat.st_size / 1024, 1),
                        modified=datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
                        kind=kind,
                    )
                )
    return out


def delete_file(rel_path: str) -> None:
    """Delete one stored file. Only files inside managed folders are allowed."""
    ensure_dirs()
    p = (PROJECT_ROOT / rel_path).resolve()
    allowed = [d.resolve() for d in (DOWNLOAD_DIR, REPORT_DIR)]
    if p.parent.resolve() not in allowed or not p.is_file():
        raise ValueError(f"Not a managed file: {rel_path!r}")
    p.unlink()


def save_report(filename: str, content: str) -> Path:
    """Write a generated report into reports/ and return its path."""
    ensure_dirs()
    p = _safe_child(REPORT_DIR, filename)
    p.write_text(content, encoding="utf-8")
    return p

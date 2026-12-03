"""Free NSE report downloaders (F&O bhavcopy) with local caching.

NSE publishes daily bhavcopy (end-of-day report) files free of charge on
https://archives.nseindia.com — no account, no API key, no cost.

We use the F&O (derivatives) bhavcopy because it contains everything this
app needs in ONE file per day:
  * futures OHLC for every index/stock  -> price history for pattern mining
  * option strike-wise open interest    -> OI-based support/resistance zones

Files are downloaded once, stored locally in data/downloads/, and reused
on later runs so repeat analysis is fast and cheap. Users can delete any
file from the app at any time.
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from .storage import DOWNLOAD_DIR, ensure_dirs

# ---------------------------------------------------------------------------
# NSE archive URLs (free, public)
# ---------------------------------------------------------------------------
FO_URL = "https://archives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{yyyymmdd}_F_DAILY.CSV"
CM_URL = "https://archives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_DAILY.CSV"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
    "Connection": "keep-alive",
}

TIMEOUT = 60
MAX_RETRIES = 3


class NseDownloadError(RuntimeError):
    """Raised when an NSE report cannot be fetched."""


def _yyyymmdd(d: date) -> str:
    return d.strftime("%Y%m%d")


def local_path(report_type: str, d: date) -> Path:
    """Local cache path, e.g. data/downloads/FO_20241202.csv"""
    ensure_dirs()
    return DOWNLOAD_DIR / f"{report_type}_{d.isoformat()}.csv"


def download_report(d: date, report_type: str = "FO", force: bool = False) -> Path:
    """Download one daily bhavcopy (if not already cached) and return its path.

    Raises NseDownloadError if the file does not exist on NSE (e.g. the date
    was a weekend or market holiday).
    """
    path = local_path(report_type, d)
    if path.exists() and not force:
        return path

    url = (FO_URL if report_type == "FO" else CM_URL).format(yyyymmdd=_yyyymmdd(d))
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with requests.Session() as sess:
                sess.headers.update(HEADERS)
                # visiting the main site first sets the cookies Akamai expects
                sess.get("https://www.nseindia.com/", timeout=TIMEOUT)
                r = sess.get(url, timeout=TIMEOUT)
            if r.status_code == 200 and not r.text.lstrip().startswith("<"):
                path.write_bytes(r.content)
                return path
            last_err = NseDownloadError(
                f"NSE returned HTTP {r.status_code} for {d} ({report_type}) "
                f"- probably a weekend/holiday or a date with no trading."
            )
        except requests.RequestException as exc:  # network level failure
            last_err = exc
        time.sleep(1.5 * attempt)  # gentle backoff
    raise NseDownloadError(
        f"Could not download {report_type} report for {d}: {last_err}"
    )


def is_trading_day(d: date, report_type: str = "FO") -> bool:
    try:
        download_report(d, report_type)
        return True
    except NseDownloadError:
        return False


def nearest_trading_day_on_or_before(d: date, report_type: str = "FO") -> date | None:
    """Walk backwards day by day until an NSE report exists."""
    for _ in range(10):
        if is_trading_day(d, report_type):
            return d
        d -= timedelta(days=1)
    return None


def next_trading_day(d: date) -> date:
    """Next weekday after d. (NSE holidays inside the week are handled by the
    app at analysis time: if the report for this day is missing, the app
    automatically uses the following available report.)"""
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:  # 5=Sat, 6=Sun
        nxt += timedelta(days=1)
    return nxt


def download_history(end_day: date, n_days: int, report_type: str = "FO",
                     progress=None) -> tuple[list[date], list[date]]:
    """Download the last n trading-day reports ending at end_day.

    Returns (successful_dates, failed_dates). Files already on disk are
    reused, never re-downloaded.
    """
    got: list[date] = []
    failed: list[date] = []
    d = end_day
    while len(got) < n_days and (end_day - d).days < n_days * 2 + 30:
        try:
            download_report(d, report_type)
            got.append(d)
        except NseDownloadError:
            failed.append(d)
        if progress:
            progress(len(got), n_days)
        d -= timedelta(days=1)
        if d.weekday() >= 5:
            d -= timedelta(days=2) if d.weekday() == 6 else timedelta(days=1)
    return sorted(got), sorted(failed)


# ---------------------------------------------------------------------------
# Parsing the F&O bhavcopy
# ---------------------------------------------------------------------------
def load_report(d: date, report_type: str = "FO") -> pd.DataFrame:
    """Load a cached daily bhavcopy into a DataFrame."""
    path = local_path(report_type, d)
    if not path.exists():
        download_report(d, report_type)
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def get_underlyings(d: date) -> list[str]:
    """All underlyings that have derivatives on that day (NIFTY, BANKNIFTY, ...)."""
    df = load_report(d, "FO")
    if "FinInstrmTp" in df.columns and "FinInstrmId" in df.columns:
        ids = df.loc[df["FinInstrmTp"].isin(["IDO", "IDO1"]), "FinInstrmId"]
        if len(ids):
            return sorted(ids.unique().tolist())
    return sorted(df["TckrSymb"].dropna().unique().tolist())


def get_expiries(d: date, underlying: str) -> list[date]:
    """All option/future expiry dates available for an underlying on a day."""
    df = load_report(d, "FO")
    if "FinInstrmId" in df.columns:
        df = df[df["FinInstrmId"] == underlying]
    df = df[df["XpryDt"].notna()]
    exps = pd.to_datetime(df["XpryDt"], errors="coerce", format="%Y-%m-%d").dropna()
    return sorted(set(exps.dt.date.tolist()))


def default_expiry(d: date, underlying: str) -> date | None:
    """Nearest expiry on or after the selected trading date (auto-load default)."""
    exps = get_expiries(d, underlying)
    if not exps:
        return None
    future = [e for e in exps if e >= d]
    return future[0] if future else exps[-1]


def load_futures_history(dates: list[date], underlying: str,
                         expiry: date | None = None) -> pd.DataFrame:
    """Daily OHLC history of the futures for `underlying`.

    For each day we use the contract of the expiry nearest to the chosen
    expiry (default: nearest listed expiry) so the series stays tradable
    and relevant to the selected expiry context.
    """
    rows = []
    for d in dates:
        try:
            df = load_report(d, "FO")
        except Exception:
            continue
        if "FinInstrmId" in df.columns:
            df = df[df["FinInstrmId"] == underlying]
        fut = df[df["FinInstrmTp"].isin(["FUTIDX", "FUTSTK", "FUTIVX", "FUTCUR", "FUTCOM"])]
        if fut.empty:
            continue
        fut = fut.copy()
        fut["XpryDt"] = pd.to_datetime(fut["XpryDt"], errors="coerce", format="%Y-%m-%d").dt.date
        if expiry is not None and fut["XpryDt"].notna().any():
            avail = fut[fut["XpryDt"].notna()]
            pick = avail.iloc[(avail["XpryDt"] - expiry).abs().argmin()]
        else:
            avail = fut[fut["XpryDt"].notna()]
            pick = avail.iloc[0] if len(avail) else fut.iloc[0]
        rows.append(
            {
                "date": d,
                "open": float(pick["OpnPric"]),
                "high": float(pick["HghPric"]),
                "low": float(pick["LwPric"]),
                "close": float(pick["ClsPric"]),
                "volume": float(pick.get("TtlTradgVol", 0) or 0),
                "expiry": pick.get("XpryDt"),
            }
        )
    hist = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return hist


def load_option_oi(d: date, underlying: str, expiry: date | None) -> pd.DataFrame:
    """Option strike rows (strike, type, OI, change in OI) for one day.

    These power the open-interest support/resistance zones.
    """
    df = load_report(d, "FO")
    if "FinInstrmId" in df.columns:
        df = df[df["FinInstrmId"] == underlying]
    opt = df[df["FinInstrmTp"].isin(["IDO", "IDO1"])].copy()
    if opt.empty and "OptnTp" in df.columns:
        opt = df[df["OptnTp"].isin(["CE", "PE"])].copy()
    if opt.empty:
        return pd.DataFrame(columns=["strike", "type", "oi", "oi_change"])
    opt["XpryDt"] = pd.to_datetime(opt["XpryDt"], errors="coerce", format="%Y-%m-%d").dt.date
    if expiry is not None:
        near = opt[opt["XpryDt"] == expiry]
        if not near.empty:
            opt = near
    out = pd.DataFrame(
        {
            "strike": pd.to_numeric(opt["StrkPric"], errors="coerce"),
            "type": opt["OptnTp"].str.strip().str.upper(),
            "oi": pd.to_numeric(opt["OpnIntrst"], errors="coerce").fillna(0),
            "oi_change": pd.to_numeric(opt["ChngInOpnIntrst"], errors="coerce").fillna(0),
        }
    ).dropna(subset=["strike"])
    out = out[out["type"].isin(["CE", "PE"])]
    return out.groupby(["strike", "type"], as_index=False).agg({"oi": "sum", "oi_change": "sum"})

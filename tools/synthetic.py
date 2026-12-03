"""Synthetic market data generator used ONLY for offline testing/demo.

Shapes mirror the real NSE F&O bhavcopy columns so the parser paths are
exercised without needing live NSE access. A mean-reverting random walk
is used so that price genuinely reacts at extremes - that gives the ML
backtest a realistic, learnable signal.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd


def trading_days(ending: date, n: int) -> list[date]:
    days = []
    d = ending
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d -= timedelta(days=1)
    return sorted(days)


def make_history(n: int = 140, seed: int = 7, start: float = 24500.0
                 ) -> pd.DataFrame:
    """OHLC history with mean reversion -> levels genuinely get respected."""
    rng = np.random.default_rng(seed)
    days = trading_days(date(2026, 11, 27), n)
    closes, level = [], start
    reverts = []
    for _ in days:
        shock = rng.normal(0, 55)
        level = level + (shock + (start - level) * 0.08)
        reverts.append(True)
        closes.append(level)
    closes = np.array(closes)
    opens = closes + rng.normal(0, 25, n)
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0, 45, n))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0, 45, n))
    return pd.DataFrame(
        {"date": days, "open": opens, "high": highs, "low": lows,
         "close": closes, "volume": rng.integers(1e5, 5e5, n).astype(float)}
    )


def make_oi_df(close: float, seed: int = 3) -> pd.DataFrame:
    """Synthetic option OI around the close (call walls above, put below)."""
    rng = np.random.default_rng(seed)
    base = int(round(close / 50.0)) * 50
    strikes = [base + k * 50 for k in range(-8, 9)]
    rows = []
    for s in strikes:
        dist = abs(s - close)
        oi_ce = max(0.0, rng.normal(3.0, 1.0)) * np.exp(-dist / 400) * 1e6
        oi_pe = max(0.0, rng.normal(3.0, 1.0)) * np.exp(-dist / 400) * 1e6
        rows.append({"strike": float(s), "type": "CE", "oi": oi_ce,
                     "oi_change": oi_ce * rng.normal(0.05, 0.15)})
        rows.append({"strike": float(s), "type": "PE", "oi": oi_pe,
                     "oi_change": oi_pe * rng.normal(0.05, 0.15)})
    return pd.DataFrame(rows)


def make_bhavcopy_csv(day: date, underlying: str = "NIFTY",
                      close: float = 24500.0) -> str:
    """One synthetic F&O bhavcopy CSV (string) mimicking the real columns."""
    rng = np.random.default_rng(int(day.strftime("%Y%m%d")) % (2**31))
    expiry = day + timedelta(days=(3 - day.weekday()) % 7 or 7)
    fut_open = close + rng.normal(0, 30)
    fut_high = max(fut_open, close) + abs(rng.normal(0, 40))
    fut_low = min(fut_open, close) - abs(rng.normal(0, 40))
    rows = [
        # futures row
        {"TradDt": day.isoformat(), "BizDt": day.isoformat(), "Sgmt": "IDX",
         "Src": "NA", "FinInstrmTp": "FUTIDX", "FinInstrmId": underlying,
         "ISIN": "INF0", "TckrSymb": underlying, "SctySrs": "-",
         "XpryDt": expiry.isoformat(), "FininstrmActlXpryDt": expiry.isoformat(),
         "StrkPric": None, "OptnTp": None,
         "FinInstrmNm": f"{underlying} {day.strftime('%d%b%y').upper()} FUT",
         "OpnPric": round(fut_open, 2), "HghPric": round(fut_high, 2),
         "LwPric": round(fut_low, 2), "ClsPric": round(close, 2),
         "LastPric": round(close, 2), "PrvsClsgPric": round(close, 2),
         "UndrlygPric": round(close, 2), "SttlmPric": round(close, 2),
         "OpnIntrst": 9000000, "ChngInOpnIntrst": 120000,
         "TtlTradgVol": int(rng.integers(1e5, 9e5)),
         "TtlTrfVal": int(rng.integers(1e9, 9e9)),
         "TtlNbOfTxsExctd": int(rng.integers(1e4, 9e4)),
         "SsnId": "N", "NewBrdLotQty": 75, "Rmks": None, "RptDt": day,
         "UnitOfMeasr": " Units", "Moneyness": "AT", "CorpActnRptCode": "NA",
         "PrvsClsgPric_2": round(close, 2), "PrvsClsgPric_3": round(close, 2),
         "PrvsClsgPric_4": round(close, 2), "PrvsClsgPric_5": round(close, 2)},
    ]
    # option rows
    base = int(round(close / 50.0)) * 50
    for k in range(-8, 9):
        s = base + k * 50
        dist = abs(s - close)
        for opt in ("CE", "PE"):
            oi = max(1e3, rng.normal(3e6, 1e6)) * np.exp(-dist / 400)
            rows.append({"TradDt": day.isoformat(), "BizDt": day.isoformat(),
                         "Sgmt": "IDX", "Src": "NA", "FinInstrmTp": "IDO",
                         "FinInstrmId": underlying, "ISIN": "INF0",
                         "TckrSymb": f"{underlying}{day.strftime('%d%b%y').upper()}{opt}",
                         "SctySrs": "-", "XpryDt": expiry.isoformat(),
                         "FininstrmActlXpryDt": expiry.isoformat(),
                         "StrkPric": float(s), "OptnTp": opt,
                         "FinInstrmNm": f"{underlying} {s} {opt}",
                         "OpnPric": 0, "HghPric": 0, "LwPric": 0, "ClsPric": 0,
                         "LastPric": 0, "PrvsClsgPric": 0, "UndrlygPric": 0,
                         "SttlmPric": 0, "OpnIntrst": int(oi),
                         "ChngInOpnIntrst": int(oi * rng.normal(0.05, 0.2)),
                         "TtlTradgVol": 0, "TtlTrfVal": 0,
                         "TtlNbOfTxsExctd": 0, "SsnId": "N", "NewBrdLotQty": 75,
                         "Rmks": None, "RptDt": day, "UnitOfMeasr": " Units",
                         "Moneyness": "AT", "CorpActnRptCode": "NA",
                         "PrvsClsgPric_2": 0, "PrvsClsgPric_3": 0,
                         "PrvsClsgPric_4": 0, "PrvsClsgPric_5": 0})
    return pd.DataFrame(rows).to_csv(index=False)

"""Pattern-based candidate support/resistance levels.

NO pivot-point or other standard formulas are used anywhere in this file.
Every candidate is derived from patterns actually visible in the free NSE
data:

  1. Swing highs / swing lows      - local extremes of recent sessions
  2. Previous day & 2-day high/low - where the market actually turned
  3. Multi-day congestion zones    - price areas where many recent closes
                                     clustered (densest histogram bins)
  4. Option open-interest walls    - strikes with the heaviest OI act as
                                     barriers in the live market
  5. Psychological round numbers   - multiples of 50/100 near the close

All candidates are filtered to a user-controlled band around the previous
trading day's close (default +/-2.5%), so levels stay relevant for the
next intraday session.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SIDE_SUPPORT = "SUPPORT"
SIDE_RESISTANCE = "RESISTANCE"

FEATURE_COLUMNS = [
    "dist_pct",          # distance from prev close, in %
    "atr_ratio",         # distance / ATR(14)
    "side_is_res",       # 1 for resistance, 0 for support
    "touches_20d",       # how often price came near this level in 20 days
    "congestion_share",  # share of recent closes in this level's zone
    "oi_share",          # OI at this strike / total OI (0 when not an OI level)
    "oi_change_share",   # same for the day's change in OI
    "is_round",          # round-number level
    "is_swing",          # swing high/low level
    "is_prev_day",       # yesterday's high/low
    "day_of_week",       # 0=Mon .. 4=Fri
    "days_to_expiry",    # calendar days to selected expiry
]


@dataclass
class Candidate:
    level: float
    side: str
    source: str                      # human-readable origin of the level
    features: dict = field(default_factory=dict)


def atr(hist: pd.DataFrame, idx: int, period: int = 14) -> float:
    """Average True Range ending at row idx (inclusive)."""
    start = max(1, idx - period + 1)
    trs = []
    for i in range(start, idx + 1):
        h, lo, pc = hist.loc[i, "high"], hist.loc[i, "low"], hist.loc[i - 1, "close"]
        trs.append(max(h - lo, abs(h - pc), abs(lo - pc)))
    return float(np.mean(trs)) if trs else float(h - lo)


def _swing_points(hist: pd.DataFrame, idx: int, lookback: int = 10,
                  order: int = 2) -> tuple[list[float], list[float]]:
    """Local swing highs/lows within the last `lookback` completed bars.

    A swing high needs `order` lower highs on both sides - a pure price
    pattern, not a formula.
    """
    highs, lows = [], []
    start = max(order, idx - lookback)
    for i in range(start, idx - order + 1):
        window_h = hist["high"].iloc[i - order : i + order + 1]
        window_l = hist["low"].iloc[i - order : i + order + 1]
        if hist["high"].iloc[i] == window_h.max() and (window_h == hist["high"].iloc[i]).sum() == 1:
            highs.append(float(hist["high"].iloc[i]))
        if hist["low"].iloc[i] == window_l.min() and (window_l == hist["low"].iloc[i]).sum() == 1:
            lows.append(float(hist["low"].iloc[i]))
    return highs, lows


def _congestion_zones(hist: pd.DataFrame, idx: int, bins: int = 14,
                      lookback: int = 20) -> list[tuple[float, float]]:
    """Densest price zones of the last `lookback` closes (volume of time
    spent at a price = congestion -> future support/resistance)."""
    start = max(1, idx - lookback)
    closes = hist["close"].iloc[start:idx].to_numpy()
    if len(closes) < 5:
        return []
    lo, hi = closes.min(), closes.max()
    if hi <= lo:
        return []
    counts, edges = np.histogram(closes, bins=bins, range=(lo, hi))
    if counts.sum() == 0:
        return []
    total = counts.sum()
    zones = []
    for c, e0, e1 in zip(counts, edges[:-1], edges[1:], strict=False):
        if c / total >= 0.15:  # zone held >=15% of recent sessions
            zones.append(((e0 + e1) / 2, c / total))
    return zones


def _oi_levels(oi_df: pd.DataFrame, close: float, band: float, top_n: int = 3
               ) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Top resistance (call OI) and support (put OI) strikes inside the band.

    Returns (resistance_strikes, support_strikes); each item is
    (strike, oi_share, oi_change_share).
    """
    if oi_df is None or oi_df.empty:
        return [], []
    total_oi = oi_df["oi"].sum() or 1.0
    tot_chg = oi_df["oi_change"].abs().sum() or 1.0

    def _pick(opt_type: str, side_filter) -> list[tuple[float, float, float]]:
        sub = oi_df[(oi_df["type"] == opt_type) & side_filter(oi_df["strike"])]
        sub = sub.sort_values("oi", ascending=False).head(top_n)
        return [
            (
                float(r.strike),
                float(r.oi / total_oi),
                float(r.oi_change / tot_chg),
            )
            for r in sub.itertuples()
            if abs(r.strike - close) / close <= band
        ]

    res = _pick("CE", lambda s: s >= close)
    sup = _pick("PE", lambda s: s <= close)
    return res, sup


def _round_numbers(close: float, band: float) -> list[float]:
    """Psychological levels (multiples of 50/100) near the close."""
    out = set()
    for step in (50.0, 100.0):
        k = np.arange(close * (1 - band) // step, close * (1 + band) // step + 2) * step
        out.update(float(x) for x in k if abs(x - close) / close <= band and x > 0)
    return sorted(out)


def generate_candidates(
    hist: pd.DataFrame,
    idx: int,
    oi_df: pd.DataFrame | None = None,
    expiry_date=None,
    band: float = 0.025,
    merge_tol_atr: float = 0.15,
) -> list[Candidate]:
    """Candidate levels for the session AFTER bar `idx`, using only data
    available up to and including bar `idx`."""
    if idx < 5:
        return []
    prev_close = float(hist.loc[idx, "close"])
    a = atr(hist, idx)
    tol = merge_tol_atr * a

    raw: list[Candidate] = []

    # 1. swing highs / lows
    highs, lows = _swing_points(hist, idx)
    for h in highs:
        raw.append(Candidate(h, SIDE_RESISTANCE, "swing high"))
    for lo in lows:
        raw.append(Candidate(lo, SIDE_SUPPORT, "swing low"))

    # 2. previous day and 2-day extremes
    for k, label in ((1, "previous day"), (2, "2-day")):
        if idx - k >= 0:
            raw.append(Candidate(
                float(hist.loc[idx - k, "high"]), SIDE_RESISTANCE, f"{label} high"))
            raw.append(Candidate(float(hist.loc[idx - k, "low"]), SIDE_SUPPORT, f"{label} low"))

    # 3. congestion zones
    for center, _share in _congestion_zones(hist, idx):
        raw.append(Candidate(float(center), SIDE_SUPPORT, "congestion zone"))
        raw.append(Candidate(float(center), SIDE_RESISTANCE, "congestion zone"))

    # 4. OI walls
    res_oi, sup_oi = _oi_levels(oi_df, prev_close, band)
    for strike, share, chg in res_oi:
        c = Candidate(strike, SIDE_RESISTANCE, "call OI wall")
        c.features = {"oi_share": share, "oi_change_share": chg}
        raw.append(c)
    for strike, share, chg in sup_oi:
        c = Candidate(strike, SIDE_SUPPORT, "put OI wall")
        c.features = {"oi_share": share, "oi_change_share": chg}
        raw.append(c)

    # 5. round numbers
    for r in _round_numbers(prev_close, band):
        raw.append(Candidate(r, SIDE_SUPPORT, "round number"))
        raw.append(Candidate(r, SIDE_RESISTANCE, "round number"))

    # ---- keep only levels inside the band around previous close --------
    kept: list[Candidate] = []
    for c in raw:
        if c.level <= 0 or abs(c.level - prev_close) / prev_close > band:
            continue
        if c.side == SIDE_SUPPORT and c.level > prev_close * 1.001:
            continue  # support must sit at/below prev close
        if c.side == SIDE_RESISTANCE and c.level < prev_close * 0.999:
            continue  # resistance must sit at/above prev close
        kept.append(c)

    # ---- merge near-duplicates (keep richest features) ------------------
    kept.sort(key=lambda c: (c.side, c.level))
    merged: list[Candidate] = []
    for c in kept:
        if merged and merged[-1].side == c.side and abs(merged[-1].level - c.level) <= tol:
            base = merged[-1]
            base.source = f"{base.source} + {c.source}"
            base.features = {**{k: 0.0 for k in ()}, **base.features, **c.features}
            base.level = (base.level + c.level) / 2
        else:
            merged.append(c)

    # ---- attach the full feature vector ---------------------------------
    closes_20 = hist["close"].iloc[max(0, idx - 20) : idx + 1]
    dow = pd.Timestamp(hist.loc[idx, "date"]).weekday()
    dte = (expiry_date - hist.loc[idx, "date"]).days if expiry_date else 0

    for c in merged:
        near = (closes_20 - c.level).abs() <= 0.3 * a
        f = {
            "dist_pct": (c.level - prev_close) / prev_close * 100.0,
            "atr_ratio": (c.level - prev_close) / a if a else 0.0,
            "side_is_res": 1.0 if c.side == SIDE_RESISTANCE else 0.0,
            "touches_20d": float(near.sum()),
            "congestion_share": 1.0 if "congestion" in c.source else 0.0,
            "oi_share": float(c.features.get("oi_share", 0.0)),
            "oi_change_share": float(c.features.get("oi_change_share", 0.0)),
            "is_round": 1.0 if "round" in c.source else 0.0,
            "is_swing": 1.0 if "swing" in c.source else 0.0,
            "is_prev_day": 1.0 if "previous day" in c.source else 0.0,
            "day_of_week": float(dow),
            "days_to_expiry": float(max(dte, 0)),
        }
        c.features = f
    return merged


# ---------------------------------------------------------------------------
# Labelling for backtesting
# ---------------------------------------------------------------------------
def label_candidate(hist: pd.DataFrame, idx: int, cand: Candidate,
                    tol_atr: float = 0.30) -> int | None:
    """Did the level REACT on the next session?

    SUPPORT success:  next low comes within tol of the level (touch) and the
                      day closes back ABOVE it (bounce - buyers defended it).
    RESISTANCE success: next high comes within tol (touch) and the day closes
                      back BELOW it (rejection - sellers defended it).

    A level that is sliced straight through with no reaction is a failure -
    exactly what we want the model to learn to avoid.
    """
    nxt = idx + 1
    if nxt >= len(hist):
        return None
    a = atr(hist, idx)
    tol = tol_atr * a
    lo, hi, cl = (float(hist.loc[nxt, "low"]), float(hist.loc[nxt, "high"]),
                  float(hist.loc[nxt, "close"]))
    if cand.side == SIDE_SUPPORT:
        touched = lo <= cand.level + tol
        held = cl > cand.level
    else:
        touched = hi >= cand.level - tol
        held = cl < cand.level
    return int(touched and held)


def build_dataset(hist: pd.DataFrame, oi_by_day: dict | None = None,
                  expiry_date=None, band: float = 0.025,
                  min_bars: int = 25) -> pd.DataFrame:
    """Turn history into a labelled ML dataset (one row per candidate per day)."""
    rows = []
    for idx in range(min_bars, len(hist) - 1):
        oi_df = oi_by_day.get(hist.loc[idx, "date"]) if oi_by_day else None
        for cand in generate_candidates(hist, idx, oi_df, expiry_date, band):
            y = label_candidate(hist, idx, cand)
            if y is None:
                continue
            rows.append({**cand.features, "label": y,
                         "date": hist.loc[idx, "date"], "level": cand.level,
                         "side": cand.side, "source": cand.source,
                         "next_date": hist.loc[idx + 1, "date"]})
    return pd.DataFrame(rows)

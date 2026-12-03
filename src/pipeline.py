"""End-to-end orchestration: download -> analyse -> predict -> report.

This is the single entry point the Streamlit UI calls, so the whole flow
stays testable without a browser.
"""

from __future__ import annotations

from datetime import date

from . import backtest, features, nse_reports, report


def prepare_analysis(trading_date: date, underlying: str,
                     expiry: date | None, history_days: int = 90,
                     band: float = 0.025, retrain: bool = False,
                     progress=None) -> dict:
    """Full flow. Returns a result dict the UI renders.

    `trading_date` is the date the user wants levels FOR the session after
    it (e.g. an expiry day), matching the requested behaviour:
    pick 1 Dec (expiry) -> levels for the next trading day.
    """
    # -- 1. resolve the analysis date to a real trading day ----------------
    analysis_day = nse_reports.nearest_trading_day_on_or_before(trading_date)
    if analysis_day is None:
        raise RuntimeError(
            f"No NSE report found near {trading_date}. Check your internet "
            "connection (NSE blocks some VPNs/overseas IPs)."
        )

    # -- 2. download the report history (cached - only missing days) -------
    dates, failed = nse_reports.download_history(
        analysis_day, history_days,
        progress=(lambda g, t: progress("Downloading NSE reports", g / t))
        if progress else None,
    )

    # -- 3. resolve expiry (auto = nearest on/after the trading date) ------
    if expiry is None:
        expiry = nse_reports.default_expiry(analysis_day, underlying)
    oi_today = nse_reports.load_option_oi(analysis_day, underlying, expiry)

    # -- 4. futures price history ------------------------------------------
    hist = nse_reports.load_futures_history(dates, underlying, expiry)
    if len(hist) < 30:
        raise RuntimeError(
            f"Only {len(hist)} days of futures data for {underlying}. "
            "Try a longer history or check the underlying symbol."
        )

    # -- 5. labelled dataset + autonomous model selection -------------------
    # OI history per day for training (uses cache; a little slower, better)
    oi_by_day: dict = {}
    if progress:
        progress("Building pattern dataset", None)
    dataset = features.build_dataset(hist, oi_by_day, expiry, band)

    model_info: dict
    if retrain or backtest.load_model() is None:
        if progress:
            progress("Backtesting candidate models", None)
        model_info = backtest.select_best_model(dataset)
    else:
        model_info = backtest.load_metrics() or {}
    model_bundle = backtest.load_model()
    if model_bundle is None:
        raise RuntimeError("Model training failed - see data/models logs.")

    # -- 6. today's candidates + prediction ---------------------------------
    idx = len(hist) - 1
    prev_close = float(hist.loc[idx, "close"])
    candidates = features.generate_candidates(hist, idx, oi_today, expiry, band)
    if not candidates:
        raise RuntimeError("No candidate levels found near the previous close.")
    candidates = backtest.predict_levels(candidates, model_bundle)

    target_day = nse_reports.next_trading_day(analysis_day)
    table = report.levels_table(candidates, top_n=2)
    html = report.build_report(
        table, underlying, analysis_day, target_day, expiry, prev_close,
        model_info,
        oi_note=(f"OI walls from {len(oi_today)} option strikes of the "
                 f"{expiry} expiry." if expiry and len(oi_today)
                 else "No option OI data available for this expiry."),
    )
    saved = report.save_reports(table, html, underlying, target_day)

    return {
        "analysis_date": analysis_day,
        "target_date": target_day,
        "expiry": expiry,
        "prev_close": prev_close,
        "history": hist,
        "candidates": candidates,
        "table": table,
        "html_report": html,
        "saved_reports": saved,
        "model_info": model_info,
        "dataset_size": len(dataset),
        "failed_downloads": len(failed),
    }

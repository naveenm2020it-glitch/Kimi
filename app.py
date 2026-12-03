"""NSE Support & Resistance Analyzer - point-and-click Streamlit app.

Designed for users with no coding knowledge:
  1. double-click run_app.bat (Windows) or run_app.sh (Mac/Linux)
  2. the browser opens this app
  3. pick a trading date + expiry, press one button, get levels + reports
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src import nse_reports, storage
from src.pipeline import prepare_analysis

st.set_page_config(page_title="NSE S/R Analyzer", page_icon="📈", layout="wide")

# ---------------------------------------------------------------------------
# Sidebar - all user inputs live here
# ---------------------------------------------------------------------------
st.sidebar.title("📈 NSE S/R Analyzer")
st.sidebar.caption("100% free · uses official NSE daily reports")

today = date.today()
default_day = today - timedelta(days=1)

trading_date = st.sidebar.date_input(
    "Trading date (levels will be for the NEXT trading day)",
    value=default_day,
    help="Pick any date - if the market was closed the app automatically "
         "uses the nearest earlier trading day. E.g. pick an expiry day to "
         "get levels for the next session.",
)
underlying = st.sidebar.text_input(
    "Underlying (index or stock with F&O)", value="NIFTY"
).strip().upper()

history_days = st.sidebar.slider("History length for backtesting (trading days)",
                                 min_value=40, max_value=250, value=90)
band_pct = st.sidebar.slider("Max distance of levels from previous close (%)",
                             min_value=0.5, max_value=5.0, value=2.5, step=0.5) / 100.0

# Expiry: auto-loaded as the nearest applicable expiry once reports are
# fetched; user can override afterwards.
if "expiries" not in st.session_state:
    st.session_state["expiries"] = []
expiry_options = st.session_state["expiries"]
expiry_label = st.sidebar.selectbox(
    "Expiry (auto-loaded by default - you can change it)",
    options=["Auto (nearest applicable)", *expiry_options],
)
retrain = st.sidebar.checkbox("Re-run model backtesting (optional)", value=False)

run = st.sidebar.button("🚀 Download NSE reports & analyse", type="primary",
                        use_container_width=True)

# ---------------------------------------------------------------------------
# File manager - see & delete anything stored locally
# ---------------------------------------------------------------------------
with st.sidebar.expander("🗂️ Manage downloaded files"):
    files = storage.list_files()
    if not files:
        st.caption("Nothing stored yet.")
    for f in files:
        c1, c2 = st.columns([3, 1])
        kind = "NSE report" if f.kind == "nse_report" else "Analysis report"
        c1.caption(f"{f.name}\n{kind} · {f.size_kb} KB · {f.modified}")
        if c2.button("Delete", key=f"del_{f.rel_path}"):
            try:
                storage.delete_file(f.rel_path)
                st.toast(f"Deleted {f.name}")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------
st.title("Support & Resistance levels for the next NSE trading day")
st.caption("Levels are mined from patterns in free official NSE reports "
           "(futures OHLC + option open interest) and ranked by the "
           "best backtested ML model. No pivot formulas anywhere.")

if run:
    try:
        bar = st.progress(0.0, text="Starting…")

        def prog(msg, frac):
            bar.progress(min(max(frac or 0.0, 0.05), 0.95), text=msg)

        result = prepare_analysis(
            trading_date, underlying,
            None if expiry_label.startswith("Auto") else date.fromisoformat(expiry_label),
            history_days=history_days, band=band_pct, retrain=retrain, progress=prog,
        )
        st.session_state["result"] = result
        bar.progress(1.0, text="Done")
        st.success(
            f"Analysis date: **{result['analysis_date']}** → levels for "
            f"**{result['target_date']}** · Expiry: **{result['expiry']}**"
        )
        # make expiries available for manual override on the next run
        try:
            exps = nse_reports.get_expiries(result["analysis_date"], underlying)
            st.session_state["expiries"] = [e.isoformat() for e in exps]
        except Exception:
            pass
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        st.info("Tip: NSE blocks some VPNs and non-India IPs. If downloads "
                "fail, turn off your VPN. Weekends/holidays are handled "
                "automatically.")

result = st.session_state.get("result")
if result:
    pc = result["prev_close"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Previous close", f"{pc:,.2f}")
    best = result["model_info"].get("best_model", "n/a")
    sel = result["model_info"].get("selection", [])
    best_row = next((r for r in sel if r["model"] == best), {})
    c2.metric("Model (auto-selected)", best)
    c3.metric("Backtest top-2 hit rate",
              f"{best_row.get('top2_hit_rate', 0)*100:.1f}%")
    c4.metric("Backtest window", best_row.get("test_window", "n/a"))

    st.subheader("Levels for the next intraday session")
    st.dataframe(result["table"], use_container_width=True, hide_index=True)

    # chart: recent futures closes with the levels marked
    hist = result["history"].tail(40).copy()
    chart = pd.DataFrame({"close": hist["close"].values}, index=hist["date"])
    levels = result["table"]["Level"].tolist()
    for i, lv in enumerate(levels):
        chart[f"Level {i+1}"] = lv
    st.subheader("Last 40 sessions vs. the levels")
    st.line_chart(chart)

    # model selection journey - fully transparent
    with st.expander("🔬 How the model was chosen (automatic backtesting)"):
        if sel:
            st.table(pd.DataFrame(sel)[
                ["model", "auc", "top2_hit_rate", "random_baseline", "score"]
            ])
        st.caption(result["model_info"].get("note", ""))

    # downloads - also persisted in reports/ (deletable in the sidebar)
    st.subheader("Download your report")
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Report (HTML)", result["html_report"],
                       file_name=f"SR_{underlying}_{result['target_date']}.html",
                       mime="text/html", use_container_width=True)
    d2.download_button("⬇️ Levels (CSV)", result["table"].to_csv(index=False),
                       file_name=f"SR_{underlying}_{result['target_date']}.csv",
                       mime="text/csv", use_container_width=True)
    st.caption("Copies were also saved in the reports/ folder — delete them "
               "anytime from the sidebar file manager.")

    with st.expander("📋 Full candidate list (all patterns found)"):
        rows = []
        for c in result["candidates"]:
            rows.append({"Level": round(c.level, 2), "Side": c.side,
                         "Probability (%)": round(c.features.get("probability", 0)*100, 1),
                         "Based on": c.source})
        st.dataframe(pd.DataFrame(rows).sort_values(
            ["Side", "Probability (%)"], ascending=[True, False]),
            use_container_width=True, hide_index=True)
else:
    st.info("👈 Pick a trading date in the sidebar and press the big button. "
            "Everything else is automatic.")

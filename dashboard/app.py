"""
dashboard/app.py  -  PACU-aware OR sequencing dashboard.

Two pages:
  Schedule      the master surgical schedule as a week calendar (rooms x days, blocks coloured
                by service); click a block to compare its case order as it happened with the
                order from our model, and what each does to PACU.
  PACU metrics  test-period results: beds needed, change in the daily peak, by time of day,
                by month and by how busy the day was.

Run from this folder (it carries its own theme in .streamlit/config.toml):
    cd dashboard
    streamlit run app.py
Runs on the made-up cases and results in demo/ (see demo/make_demo.py).
"""

import streamlit as st

st.set_page_config(page_title="PACU-aware OR sequencing", page_icon="🛏️", layout="wide")

import core  # noqa: E402
import page_metrics  # noqa: E402
import page_schedule  # noqa: E402

st.markdown(
    """
    <style>
    .block-container {padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1500px;}
    h1 {font-size: 2rem !important; letter-spacing: -0.02em; margin-bottom: 0 !important;}
    h3 {letter-spacing: -0.01em;}
    .kicker {font-size: .76rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase;
             color: #4A90D9; margin-bottom: -.2rem;}
    .demo {display: inline-block; margin-left: .6rem; padding: 1px 9px; border-radius: 999px; letter-spacing: .04em;
           background: rgba(230,126,34,.16); color: #f0a35e; text-transform: none; font-weight: 600;}
    .lede {color: #b3b9c2; font-size: 1rem; line-height: 1.55; max-width: 74rem; margin: .35rem 0 1rem;}
    .lede b {color: #e6e8eb;}
    .note {color: #8b93a0; font-size: .86rem; line-height: 1.5; margin: .2rem 0 .6rem;}
    .chips {display: flex; flex-wrap: wrap; gap: 6px 8px; margin: .1rem 0 .4rem;}
    .chip {display: inline-flex; align-items: center; gap: 7px; padding: 3px 11px; border-radius: 999px;
           font-size: 12.5px; background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.09);
           color: #c9ced6;}
    .chip b {color: #e6e8eb;}
    .chip i {width: 12px; height: 12px; border-radius: 3px; display: inline-block; box-sizing: border-box;}
    /* panels: the navy gradient of the main app's prediction box */
    .blockhead, .card, div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(74, 144, 217, .16); border-radius: 12px;}
    .blockhead {border-left: 6px solid var(--c); padding: 14px 20px; margin: .2rem 0 .9rem;}
    .blockhead .t {font-size: 1.3rem; font-weight: 700; color: #f3f4f6;}
    .blockhead .s {color: #aab3c0; font-size: .95rem; margin-top: 3px;}
    .pill {display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12px; font-weight: 600;
           margin-left: 8px; vertical-align: middle;}
    .order {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing: .12em;}
    .card, div[data-testid="stMetric"] {padding: 12px 16px 10px;}
    div[data-testid="stMetricLabel"] p {color: #aab3c0;}
    div[data-testid="stMetricValue"] {font-size: 1.75rem;}
    div[data-testid="stPlotlyChart"] {background: rgba(255,255,255,.02); border: 1px solid rgba(255,255,255,.07);
                                      border-radius: 12px; padding: 8px 6px 4px; overflow: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

if not core.ready():
    st.error(
        "No scheduling results found. Run `python demo/make_demo.py` to rebuild them.")
    st.stop()

nav = st.navigation(
    [st.Page(page_schedule.render, title="Schedule", icon=":material/calendar_month:", default=True),
     st.Page(page_metrics.render, title="PACU metrics", icon=":material/monitoring:", url_path="metrics")],
    position="top",
)
nav.run()

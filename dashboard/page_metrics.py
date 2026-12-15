"""dashboard/page_metrics.py  -  Test-period PACU results of the scheduling evaluation."""

import numpy as np
import pandas as pd
import streamlit as st

import charts
import core

FOCUS = {"peakonly": ["current", "opt_full", "opt_model", "oracle"],
         "decomp": ["current", "opt_model", "opt_actualpacu", "oracle"]}
BANDS = [("≤ 6", 0, 6), ("7–8", 7, 8), ("9–10", 9, 10), ("≥ 11", 11, 99)]


def _method():
    st.markdown(
        """
        **How a schedule is tested.** For every weekday of the test period, our model orders the cases
        inside each block using predictions only (OR minutes, the chance of going to PACU, PACU minutes).
        Each schedule is then **replayed with what actually happened**: actual OR minutes, turnovers,
        whether the patient went to PACU and how long they stayed. Urgent cases and patients still in
        PACU from the night before keep their actual times in every schedule.

        **Current practice** is the booked order replayed the same way, so both schedules face exactly the
        same durations, stays and urgent cases. **Hindsight** orders the cases knowing the actual durations
        and PACU stays in advance: the most re-ordering alone could achieve with perfect forecasts.

        **The numbers**
        - *Patients in PACU*: counted for each of the day's 1,440 minutes (24 × 60). A stay runs from PACU
          arrival to leaving PACU, so discharge delays are included.
        - *Daily PACU peak*: the day's highest count. *Average daily peak*: its mean over days.
        - *Beds for 95% of days*: the smallest number of beds that is at least the daily peak on 95% of days.
        - *Beds on the busiest day*: the highest daily peak.
        - *Changes* are paired by day (our model minus current practice on the same day); the 95% intervals
          come from resampling days.
        """
    )


def render():
    avail = core.available_scenarios()
    st.markdown(f"<div class='kicker'>Results · test period{core.DEMO_TAG}</div>", unsafe_allow_html=True)
    st.title("PACU beds needed", anchor=False,
             help="Current practice is the booked order replayed in the same simulator as our model, so both "
                  "face the same durations, PACU stays and urgent cases.")
    c1, c2 = st.columns([1.4, 3], vertical_alignment="bottom")
    key = c1.selectbox("Result set", avail, format_func=lambda k: core.SCENARIOS[k]["name"], key="scenario",
                       help="  \n".join(f"**{core.SCENARIOS[k]['name']}**: {core.SCENARIOS[k]['about']}" for k in avail))
    sc = core.SCENARIOS[key]
    tag = sc["tag"]
    names = {**core.LABELS, **sc.get("labels", {})}

    S, D = core.summary(tag), core.days_table(tag)
    peaks = D.pivot(index="day", columns="policy", values="peak")
    cur, opt, ora = S.loc["current"], S.loc["opt_model"], S.loc["oracle"]
    c2.markdown(f"<p class='note' style='margin:0 0 .6rem'>{int(cur['days'])} weekdays · "
                f"{peaks.index.min():%b %Y} – {peaks.index.max():%b %Y}</p>", unsafe_allow_html=True)

    # ── Headline ────────────────────────────────────────────────────────────────
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Average daily PACU peak", f"{cur['peak_mean']:.2f} → {opt['peak_mean']:.2f}",
              delta=f"{opt['d_peak_mean']:+.2f} beds", delta_color="inverse",
              help=f"Current practice → our model. 95% interval of the change: {opt['d_peak_ci_lo']:+.2f} to "
                   f"{opt['d_peak_ci_hi']:+.2f} beds.")
    a2.metric("Beds for 95% of days", f"{int(cur['beds_95pct_days'])} → {int(opt['beds_95pct_days'])}",
              help="Smallest number of beds that covers the daily peak on 95% of days.")
    a3.metric("Beds on the busiest day", f"{int(cur['beds_100pct_days'])} → {int(opt['beds_100pct_days'])}")
    a4.metric("Days our model lowers the peak", f"{opt['days_lower']:.0%}",
              help=f"Lower on {opt['days_lower']:.0%} of days, the same on "
                   f"{1 - opt['days_lower'] - opt['days_higher']:.0%}, higher on {opt['days_higher']:.0%}.")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Hindsight: average daily peak", f"{ora['peak_mean']:.2f}", delta=f"{ora['d_peak_mean']:+.2f} beds",
              delta_color="inverse", help="Ordering with perfect forecasts of durations and PACU stays.")
    b2.metric("Share of the hindsight gain reached", f"{opt['d_peak_mean'] / ora['d_peak_mean']:.0%}",
              help="Our model's reduction divided by the hindsight reduction.")
    b3.metric("Within-day variance of the PACU count", f"{cur['var_7_21_mean']:.2f} → {opt['var_7_21_mean']:.2f}",
              delta=f"{opt['d_var_mean']:+.2f}", delta_color="inverse",
              help="Variance of patients in PACU between 07:00 and 21:00, averaged over days: lower = smoother.")
    b4.metric("Room time past 15:30, per day", f"{cur['overtime_min_mean']:.0f} → {opt['overtime_min_mean']:.0f} min",
              delta=f"{change:+d} min" if (change := round(opt["d_overtime_mean"])) else None, delta_color="inverse",
              help="Summed over rooms; the price of the new order.")
    with st.expander("How these numbers are calculated"):
        _method()

    # ── Charts ──────────────────────────────────────────────────────────────────
    pols = [p for p in core.POLICY_ORDER if p in S.index]
    focus = [p for p in FOCUS.get(key, ["current", "opt_model", "oracle"]) if p in S.index]
    st.markdown("### Every schedule against current practice")
    eff = S.loc[[p for p in pols if p != "current"], ["d_peak_mean", "d_peak_ci_lo", "d_peak_ci_hi"]]
    eff.columns = ["mean", "lo", "hi"]
    e1, e2 = st.columns([1.1, 1])
    with e1:
        st.plotly_chart(charts.effect_figure(eff, names), config=charts.CONFIG, width="stretch")
    with e2:
        st.plotly_chart(charts.coverage_figure({p: peaks[p].dropna() for p in focus}, names),
                        config=charts.CONFIG, width="stretch")

    st.markdown("### When and where the gain happens")
    t1, t2 = st.columns(2)
    with t1:
        prof = core.tod(tag)
        st.plotly_chart(charts.tod_figure(prof[[p for p in focus if p in prof.columns]], names),
                        config=charts.CONFIG, width="stretch")
    with t2:
        chg = (peaks["opt_model"] - peaks["current"])
        rows = {}
        for lab, lo, hi in BANDS:
            sel = chg[peaks["current"].between(lo, hi)]
            if len(sel):
                m, l, h = core.boot_ci(sel)
                rows[lab] = dict(mean=m, lo=l, hi=h, n=len(sel))
        st.plotly_chart(charts.busyness_figure(pd.DataFrame(rows).T), config=charts.CONFIG, width="stretch")

    if peaks.index.to_period("M").nunique() > 3:
        st.markdown("### Month by month")
        mon = peaks[focus].groupby(peaks.index.to_period("M").to_timestamp()).mean()
        st.plotly_chart(charts.monthly_figure(mon, names), config=charts.CONFIG, width="stretch")

    st.markdown("### Day by day")
    st.plotly_chart(charts.change_calendar(peaks, "current", "opt_model", names), config=charts.CONFIG,
                    width="stretch")

    with st.expander("Full table"):
        cols = {"days": "Days", "peak_mean": "Average peak", "peak_sd": "SD", "peak_p95": "95th pct peak",
                "peak_max": "Highest peak", "beds_95pct_days": "Beds, 95% of days",
                "var_7_21_mean": "Within-day variance", "bed_hours_mean": "Bed-hours per day",
                "min_above_8_mean": "Minutes per day above 8 beds", "overtime_min_mean": "Room min past 15:30",
                "d_peak_mean": "Change in average peak", "d_peak_ci_lo": "CI low", "d_peak_ci_hi": "CI high"}
        tab = S.loc[pols, list(cols)].rename(columns=cols)
        tab.index = [names[p] for p in tab.index]
        st.dataframe(tab.style.format(precision=2, na_rep="–"), width="stretch")

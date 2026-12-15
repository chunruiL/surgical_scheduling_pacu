"""
tabs/scheduling.py  —  PACU-aware OR Scheduling tab

Shows the results of scheduling/evaluate.py: for each test-period weekday, the scheduled
(elective) cases are re-sequenced within their blocks, then every schedule is replayed with what
actually happened (actual OR minutes, PACU use and PACU minutes). Urgent cases and same-day
add-ons stay at their actual times in every schedule. Several result sets (scenarios) can be
shown; each is one tag of the evaluation files (see SCENARIOS and scheduling/README.md).

Reads the precomputed results of the made-up department in demo/; the optional live solve needs
OR-Tools.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scheduling import app_api
from scheduling import config as C

PERIOD = "test"

# One entry per result set: evaluation file tag, how its blocks were built, and what it shows.
SCENARIOS = {
    "service": dict(
        tag="_service", name="Service blocks (main)", block_by="service",
        about="A block is a run of cases of one service (SERVICE_CATEGORY) in a room-day: the "
              "cases of any of that service's surgeons can be put in any order, surgeons may move "
              "earlier or later and take turns. Also shows the optimizer told in advance which "
              "cases go to PACU."),
    "surgeon": dict(
        tag="", name="Surgeon blocks (original)", block_by="surgeon",
        about="A block is a surgeon's run of consecutive cases in a room-day: only the order inside "
              "each run can change. Also shows a simple rule (longest expected PACU stay first) and "
              "the optimizer on procedure-median predictions."),
    "nourgent": dict(
        tag="_service_nourgent", name="Service blocks, urgent cases removed", block_by="service",
        drop_urgent=True,
        about="What-if: urgent cases (priority 0–4) are removed from the data entirely, so they take "
              "no room time, surgeon time or PACU beds."),
    "peakonly": dict(
        tag="_service_peakonly_cmp", name="Peak + flatness objective only (Mar–May)",
        block_by="service", params={"w_overtime": 0.0, "w_idle": 0.0, "w_surgeon": 0.0},
        labels={"opt_model": "Optimized, peak + flatness only",
                "oracle": "Hindsight, peak + flatness only"},
        coverage=["current", "opt_full", "opt_model", "oracle"],
        about="The overtime, room-finish and surgeon-clash terms are removed from the objective. "
              "Weekdays of March–May only, next to the full objective on the same days."),
    "decomp": dict(
        tag="_service_decomp_all", name="Which forecast error matters (Mar–May)",
        block_by="service",
        coverage=["current", "opt_model", "opt_actualpacu", "oracle"],
        about="The optimizer given the actual OR durations only, or the actual PACU stays only, next "
              "to the normal optimizer (both predicted) and hindsight (both actual). Weekdays "
              "of March–May only."),
}

LABELS = {
    "actual": "As it happened",
    "current": "Current order",
    "rule_baseline": "Rule: longest PACU first (procedure medians)",
    "rule_model": "Rule: longest PACU first (model)",
    "opt_baseline": "Optimized (procedure medians)",
    "opt_model": "Optimized (model predictions)",
    "opt_full": "Optimized, full objective",
    "opt_knownuse": "Optimized, PACU use known in advance",
    "opt_actualdur": "Optimized, actual OR durations (PACU predicted)",
    "opt_actualpacu": "Optimized, actual PACU stays (OR durations predicted)",
    "oracle": "Hindsight (actual durations and PACU stays known)",
}
SHORT = {
    "actual": "As it happened", "current": "Current order",
    "rule_baseline": "Rule (medians)", "rule_model": "Rule (model)",
    "opt_baseline": "Optimized (medians)", "opt_model": "Optimized (model)",
    "opt_full": "Optimized, full objective", "opt_knownuse": "Optimized, PACU use known",
    "opt_actualdur": "Actual durations only", "opt_actualpacu": "Actual PACU only",
    "oracle": "Hindsight",
}
SHORT_OVERRIDE = {"peakonly": {"opt_model": "Peak + flatness only", "oracle": "Hindsight (peak only)"}}
COLORS = {
    "actual": "#7F8C8D", "current": "#4A90D9", "rule_baseline": "#B07CC6",
    "rule_model": "#8E44AD", "opt_baseline": "#F0B27A", "opt_model": "#E67E22",
    "opt_full": "#F5CBA7", "opt_knownuse": "#16A085", "opt_actualdur": "#8E44AD",
    "opt_actualpacu": "#D4AC0D", "oracle": "#27AE60",
}
ORDER = ["actual", "current", "rule_baseline", "rule_model", "opt_baseline", "opt_full", "opt_model",
         "opt_knownuse", "opt_actualdur", "opt_actualpacu", "oracle"]


def _layout(fig, height=380, **kw):
    fig.update_layout(height=height, margin=dict(t=30, b=20, l=10, r=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), **kw)
    return fig


# ── Data ──────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading scheduling results …")
def _results(tag: str):
    days, summary = app_api.load_results(PERIOD, tag)
    cases = app_api._read_cases(PERIOD, tag)
    return days, summary.set_index("policy"), cases


@st.cache_data(show_spinner="Building the day's PACU census …")
def _day_view(day: str, policies: tuple, tag: str, drop_urgent: bool):
    _, _, cases = _results(tag)
    return app_api.day_view(day, list(policies), PERIOD, cases_res=cases, drop_urgent=drop_urgent)


@st.cache_data
def _summary_only(tag: str):
    return pd.read_csv(app_api.result_files(PERIOD, tag)[2]).set_index("policy")


def _available() -> list:
    return [k for k, s in SCENARIOS.items() if all(p.exists() for p in app_api.result_files(PERIOD, s["tag"]))]


# ── Figures ───────────────────────────────────────────────────────────────────

def _census_fig(census: pd.DataFrame, cap: int | None, short: dict):
    fig = go.Figure()
    for p in census.columns:
        fig.add_scatter(x=census.index, y=census[p], mode="lines", line_shape="hv",
                        name=f"{short.get(p, p)} (peak {int(census[p].max())})",
                        line=dict(color=COLORS.get(p), width=2))
    if cap:
        fig.add_hline(y=cap, line_dash="dot", line_color="#95A5A6",
                      annotation_text=f"{cap} beds", annotation_position="top left")
    return _layout(fig, 360, yaxis_title="Patients in PACU",
                   xaxis=dict(tickformat="%H:%M", range=[census.index[0] + pd.Timedelta(hours=6),
                                                         census.index[0] + pd.Timedelta(hours=23)]))


def _coverage_fig(days: pd.DataFrame, policies, short: dict):
    """Share of days on which the daily peak fits in B beds; where a curve first reaches the 95%
    line is that schedule's 'beds for 95% of days'."""
    fig = go.Figure()
    lo, hi = int(days["peak"].min()), int(days["peak"].max())
    ks = np.arange(max(lo, 1), hi + 1)
    for p in policies:
        pk = days.loc[days["policy"] == p, "peak"]
        if pk.empty:
            continue
        share = [(pk <= k).mean() for k in ks]
        fig.add_scatter(x=ks, y=share, mode="lines+markers", name=short.get(p, p),
                        line=dict(color=COLORS.get(p), width=2, shape="hv"),
                        customdata=np.c_[[int((pk <= k).sum()) for k in ks]],
                        hovertemplate=short.get(p, p) + ": peak ≤ %{x} beds on %{customdata[0]} days "
                                      "(%{y:.0%})<extra></extra>")
        b = int(np.quantile(pk, .95, method="inverted_cdf"))
        fig.add_scatter(x=[b], y=[(pk <= b).mean()], mode="markers", showlegend=False, hoverinfo="skip",
                        marker=dict(size=13, symbol="circle-open", color=COLORS.get(p), line=dict(width=2.5)))
    fig.add_hline(y=0.95, line_dash="dot", line_color="#95A5A6", annotation_text="95% of days",
                  annotation_position="bottom right")
    fig = _layout(fig, 360, xaxis_title="Beds available", yaxis_title="Share of days the peak fits",
                  yaxis_tickformat=".0%", xaxis=dict(dtick=1))
    fig.update_layout(legend=dict(orientation="v", x=0.02, xanchor="left", y=0.98, yanchor="top",
                                  bgcolor="rgba(0,0,0,0.3)"))
    return fig


def _effect_fig(summary: pd.DataFrame, policies, short: dict):
    rows = summary.loc[[p for p in policies if p in summary.index and p != "current"]]
    fig = go.Figure(go.Bar(
        y=[short.get(p, p) for p in rows.index], x=rows["d_peak_mean"], orientation="h",
        marker_color=[COLORS.get(p) for p in rows.index],
        error_x=dict(type="data", symmetric=False,
                     array=rows["d_peak_ci_hi"] - rows["d_peak_mean"],
                     arrayminus=rows["d_peak_mean"] - rows["d_peak_ci_lo"]),
        text=[f"{v:+.2f}" for v in rows["d_peak_mean"]], textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Change in daily peak: %{x:+.2f} beds<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#95A5A6", line_width=1)
    return _layout(fig, 70 + 42 * len(rows), xaxis_title="Change in mean daily peak beds vs current "
                                                          "order (95% CI over days)", showlegend=False,
                   yaxis=dict(autorange="reversed"))


# ── Sections ──────────────────────────────────────────────────────────────────

def _scenarios_table(avail):
    rows = []
    for k in avail:
        s = _summary_only(SCENARIOS[k]["tag"])
        cur, opt, ora = s.loc["current"], s.loc["opt_model"], s.loc["oracle"]
        rows.append({
            "Scenario": SCENARIOS[k]["name"], "Days": int(cur["days"]),
            "Current: mean peak": f"{cur['peak_mean']:.2f}",
            "Optimized: mean peak": f"{opt['peak_mean']:.2f}",
            "Optimized vs current": f"{opt['d_peak_mean']:+.2f} [{opt['d_peak_ci_lo']:+.2f}, "
                                    f"{opt['d_peak_ci_hi']:+.2f}]",
            "Hindsight vs current": f"{ora['d_peak_mean']:+.2f}",
            "Beds, 95% of days": f"{int(cur['beds_95pct_days'])} → {int(opt['beds_95pct_days'])} → "
                                 f"{int(ora['beds_95pct_days'])}",
            "Overtime change (min/day)": f"{opt['d_overtime_mean']:+.0f}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Changes are paired by day against the current order replayed the same way; the "
               "brackets are 95% intervals over days. Beds, 95% of days: current → optimized → "
               "hindsight. Overtime change: optimized vs current. Scenarios over different days are "
               "not directly comparable: some sets cover March–May only.")


def _how_calculated():
    st.markdown(
        """
        1. **Every PACU stay.** Scheduled patients take the times of the schedule being tested,
           replayed with the day's actual OR durations, turnovers and PACU stays. Urgent patients and
           patients still in PACU from the night before keep their actual times in every schedule.
           A stay runs from PACU arrival to actual departure (the discharge delay is included).
        2. **Patients in PACU, minute by minute.** For each of the day's 1,440 minutes (24 × 60),
           count the patients in PACU. The day's highest count is its **daily peak**.
        3. **Over all days.**
           - **Mean daily peak**: the average of the daily peaks.
           - **Beds to cover 95% of days**: the smallest number of beds that is at least the daily
             peak on 95% of days (where the curve below first reaches the 95% line).
           - **Beds for the busiest day**: the highest daily peak.
        4. **Changes** are paired by day against the current order replayed the same way, so the
           replay's own effects cancel out.
        """
    )


# ── Tab ───────────────────────────────────────────────────────────────────────

def render():
    st.subheader("PACU-Aware OR Scheduling")
    st.caption("The trained models applied to made-up cases (see `demo/make_demo.py`).")
    avail = _available()
    if not avail:
        st.info(
            "No scheduling results found. Rebuild them from the made-up cases (about 25 minutes):\n\n"
            "```\npython demo/make_demo.py\n```")
        return

    key = st.selectbox("Scenario", avail, format_func=lambda k: SCENARIOS[k]["name"],
                       key="sched_scenario")
    sc = SCENARIOS[key]
    tag, drop_urgent = sc["tag"], sc.get("drop_urgent", False)
    labels = {**LABELS, **sc.get("labels", {})}
    short = {**SHORT, **SHORT_OVERRIDE.get(key, {})}
    st.caption(sc["about"])
    with st.expander("All scenarios side by side"):
        _scenarios_table(avail)

    days, summary, cases = _results(tag)
    n_days = int(days["day"].nunique())
    block_txt = ("runs of cases of one **service** in a room-day" if sc["block_by"] == "service"
                 else "each **surgeon's** run of consecutive cases in a room-day")
    st.caption(
        f"Test period **{C.TEST_START}** to **{C.TEST_END}** · {n_days} weekdays with scheduled "
        f"cases. Days, rooms and room start times stay as booked; only the **order of scheduled "
        f"(elective) cases within each block** changes, a block being {block_txt}. Every schedule "
        "is built from predictions alone, then replayed with what actually happened (actual OR "
        "minutes, PACU use and PACU minutes). "
        + ("Urgent cases are removed in this scenario." if drop_urgent else
           "Urgent cases and same-day add-ons stay at their actual times in every schedule and "
           "their PACU stays are counted."))

    cur, opt, ora = (summary.loc[p] for p in ("current", "opt_model", "oracle"))

    # ── Headline ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean daily peak, current order", f"{cur['peak_mean']:.2f} beds",
              help="Highest number of patients in PACU at the same time, averaged over days.")
    c2.metric(f"Mean daily peak, {short['opt_model'].lower()}", f"{opt['peak_mean']:.2f} beds",
              delta=f"{opt['d_peak_mean']:+.2f} beds", delta_color="inverse",
              help=f"95% CI of the change: {opt['d_peak_ci_lo']:+.2f} to {opt['d_peak_ci_hi']:+.2f}. "
                   f"Lower on {opt['days_lower']:.0%} of days, higher on {opt['days_higher']:.0%}.")
    c3.metric("Within-day variance (07:00–21:00)", f"{opt['var_7_21_mean']:.2f}",
              delta=f"{opt['d_var_mean']:+.2f} vs current", delta_color="inverse",
              help="Variance of the PACU census over the day: lower = smoother bed use.")
    c4.metric("Room overtime per day", f"{opt['overtime_min_mean']:.0f} min",
              delta=f"{opt['d_overtime_mean']:+.0f} min vs current", delta_color="inverse",
              help="Room minutes past the nominal 15:30 close, summed over rooms.")

    c5, c6, c7, _ = st.columns(4)
    c5.metric("Beds to cover 95% of days", f"{int(cur['beds_95pct_days'])} → "
              f"{int(opt['beds_95pct_days'])}", help="Current order → optimized.")
    c6.metric("Beds for the busiest day", f"{int(cur['beds_100pct_days'])} → "
              f"{int(opt['beds_100pct_days'])}", help="Current order → optimized.")
    c7.metric("Hindsight (upper bound)", f"{ora['peak_mean']:.2f} beds",
              delta=f"{ora['d_peak_mean']:+.2f} beds", delta_color="inverse",
              help="Optimized knowing each case's actual OR duration, PACU use and PACU stay in "
                   "advance: the most re-sequencing alone could achieve with perfect forecasts.")
    with st.expander("How these numbers are calculated"):
        _how_calculated()
    st.divider()

    # ── Policies compared ─────────────────────────────────────────────────────
    st.markdown("#### How much each schedule changes the daily peak")
    order = [p for p in ORDER if p in summary.index and p != "current"]
    st.plotly_chart(_effect_fig(summary, order, short), use_container_width=True)
    st.caption("Paired by day against the current order replayed in the same simulator, so "
               "simulator effects cancel. *As it happened* checks the simulator: it should be "
               "close to zero. *Rule* = put the cases with the longest expected PACU stay first "
               "in each block.")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Beds needed across days")
        cov = [p for p in sc.get("coverage", ["current", "opt_model", "oracle"]) if p in summary.index]
        st.plotly_chart(_coverage_fig(days, cov, short), use_container_width=True)
        st.caption("For each number of beds, the share of days whose PACU peak fits. Open circles: "
                   "beds needed to cover 95% of days. A curve further left needs fewer beds.")
    with right:
        st.markdown(f"#### Daily peak, current vs {short['opt_model'].lower()}")
        wide = days.pivot(index="day", columns="policy", values="peak")
        diff = (wide["opt_model"] - wide["current"]).value_counts().sort_index()
        fig = go.Figure(go.Bar(x=diff.index, y=diff.values,
                               marker_color=["#27AE60" if v < 0 else "#E74C3C" if v > 0
                                             else "#95A5A6" for v in diff.index],
                               text=diff.values, textposition="outside", cliponaxis=False))
        st.plotly_chart(_layout(fig, 360, xaxis_title="Optimized minus current peak (beds)",
                                yaxis_title="Days", showlegend=False, xaxis=dict(dtick=1)),
                        use_container_width=True)
        st.caption("Green = days the optimized order needs fewer beds at its peak.")

    with st.expander("Full comparison table"):
        cols = {"peak_mean": "Mean peak", "peak_sd": "SD", "peak_p95": "p95 peak",
                "peak_max": "Max peak", "beds_95pct_days": "Beds, 95% of days",
                "var_7_21_mean": "Within-day variance", "bed_hours_mean": "Bed-hours/day",
                "min_above_8_mean": "Min/day above 8 beds", "overtime_min_mean": "Overtime min/day",
                "sched_peak_mean": "Mean peak, scheduled cases only"}
        t = summary.loc[[p for p in ORDER if p in summary.index], list(cols)].rename(columns=cols)
        t.index = [labels.get(p, p) for p in t.index]
        st.dataframe(t.style.format(precision=2), use_container_width=True)
        bg = summary.loc["current"]
        st.caption(f"Fixed background (cases that are not re-sequenced, and patients still in PACU "
                   f"from the night before): {bg['bg_bed_hours_mean']:.1f} bed-hours per day vs "
                   f"{bg['sched_bed_hours_mean']:.1f} for scheduled cases; it adds "
                   f"{bg['peak_minus_sched_peak_mean']:.2f} beds to the average daily peak.")
    st.divider()

    # ── One day ───────────────────────────────────────────────────────────────
    st.markdown("#### Look at one day")
    wide = days.pivot(index="day", columns="policy", values="peak")
    wide["change"] = wide["opt_model"] - wide["current"]
    sort = st.radio("Order days by", ["Date", "Biggest reduction", "Busiest (current peak)"],
                    horizontal=True)
    if sort == "Biggest reduction":
        wide = wide.sort_values(["change", "current"], ascending=[True, False])
    elif sort == "Busiest (current peak)":
        wide = wide.sort_values(["current", "change"], ascending=[False, True])

    def _label(d):
        r = wide.loc[d]
        return (f"{pd.Timestamp(d):%a %Y-%m-%d} · peak {int(r['current'])} → "
                f"{int(r['opt_model'])} beds")

    pol_opts = [p for p in ORDER if p in summary.index]
    c_day, c_pol, c_cap = st.columns([2, 3, 1])
    day = c_day.selectbox("Day", list(wide.index), format_func=_label)
    pols = c_pol.multiselect("Schedules", pol_opts, default=["current", "opt_model"],
                             format_func=lambda p: short.get(p, p), key=f"pols_{key}")
    cap = c_cap.number_input("Bed line", min_value=0, max_value=30, value=10, step=1)
    if not pols:
        st.warning("Pick at least one schedule.")
        return

    view = _day_view(str(pd.Timestamp(day).date()), tuple(pols), tag, drop_urgent)
    st.plotly_chart(_census_fig(view["census"], cap or None, short), use_container_width=True)
    st.caption("Patients in PACU through the day, after replaying each schedule with what "
               "actually happened (includes patients carried over from the night before"
               + ("" if drop_urgent else " and urgent cases") + ").")

    gcols = st.columns(min(len(pols), 2))
    for i, p in enumerate(pols):
        with gcols[i % len(gcols)]:
            st.markdown(f"**{short.get(p, p)}**")
            fig = app_api.gantt_figure(view["cases"], p)
            fig.update_layout(title=None, plot_bgcolor="rgba(0,0,0,0)",
                              paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=40, b=20, l=10, r=10),
                              legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
            d0 = pd.Timestamp(day).normalize()
            fig.update_xaxes(range=[d0 + pd.Timedelta(hours=6), d0 + pd.Timedelta(hours=23)],
                             dtick=2 * 3600 * 1000, tickformat="%H:%M")
            st.plotly_chart(fig, use_container_width=True, key=f"gantt_{p}")
    st.caption("Operating rooms through the day: blue = scheduled cases (re-sequenced), grey = "
               "urgent or add-on cases (fixed), thin red = the patient's PACU stay. Hover for "
               "times.")

    with st.expander("Optimize this day now (about 15 seconds)"):
        st.caption("Re-solves the selected day with the model predictions and this scenario's "
                   "settings, and replays it. Needs OR-Tools.")
        if st.button("Run the optimizer", key="live_opt"):
            try:
                with st.spinner("Solving …"):
                    live = app_api.live_day(str(pd.Timestamp(day).date()), C.MODEL_PREDICTIONS,
                                            params={"block_by": sc["block_by"], **sc.get("params", {})},
                                            drop_urgent=drop_urgent)
                st.plotly_chart(_census_fig(live["census"], cap or None, short),
                                use_container_width=True, key="live_census")
                st.json(live.get("solve", {}), expanded=False)
            except Exception as e:  # solver missing on this machine
                st.error(f"Could not run the optimizer here: {e}")

    st.divider()
    st.markdown(
        """
        **How to read this**
        - The optimizer sees only predictions (OR minutes, the chance of using PACU and PACU
          minutes) and the day's fixed cases. The replay then uses what actually happened, so the
          gains shown are measured on the (made-up) outcomes, not on what the plan promised.
        - A PACU stay runs from arrival to actual departure, so discharge delays are included. A
          patient's stay is assumed not to depend on the order; in reality, delays grow when PACU
          is busy, so a flatter census could shorten stays a little.
        - Only the order within each block changes: days, rooms, room start times and the
          specialty allocation of each room-day stay as booked. Larger changes could do more but
          need clinical buy-in.
        """
    )

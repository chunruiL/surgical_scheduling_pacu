"""
scheduling/app_api.py  -  Functions for a Streamlit tab (no Streamlit import here).

Precomputed (after `python -m scheduling.evaluate ...`; `tag` picks a result set, e.g. "_service"):
    days, summary = load_results("test", tag)     per-day metrics, policy summary table
    view = day_view("2030-05-15", ["current", "opt_model"])
    gantt_figure(view["cases"], "opt_model")      plotly OR Gantt (rooms x time)
    census_figure(view["census"])                 plotly PACU census curves
    daily_peaks_figure(days, ["current", "opt_model", "oracle"])

Live (solves one day, ~15 s):
    view = live_day("2030-05-15", "demo/derived/pacu_predictions.csv")
"""

import numpy as np
import pandas as pd

from . import config as C
from .census import census

POLICY_COLORS = {"actual": "#7F8C8D", "current": "#4A90D9", "oracle": "#27AE60"}
_PALETTE = ["#E67E22", "#8E44AD", "#C0392B", "#16A085"]


def policy_color(p: str, i: int = 0) -> str:
    return POLICY_COLORS.get(p, _PALETTE[i % len(_PALETTE)])


def result_files(period: str = "test", tag: str = "") -> list:
    return [C.DERIVED / f"sched_eval_days_{period}{tag}.csv", C.DERIVED / f"sched_eval_cases_{period}{tag}.csv",
            C.RESULTS / f"evaluation_{period}{tag}.csv"]


def load_results(period: str = "test", tag: str = ""):
    days = pd.read_csv(C.DERIVED / f"sched_eval_days_{period}{tag}.csv", parse_dates=["day"])
    summ = pd.read_csv(C.RESULTS / f"evaluation_{period}{tag}.csv")
    return days, summ


def _read_cases(period, tag: str = ""):
    tcols = ["day", "planned_start", "sim_start", "sim_end", "sim_pacu_start", "sim_pacu_end",
             "planned_end", "planned_pacu_start", "planned_pacu_end"]
    df = pd.read_csv(C.DERIVED / f"sched_eval_cases_{period}{tag}.csv")
    for c in tcols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], format="ISO8601")
    return df


def day_census(stays: pd.DataFrame, day, hours=(0, 24)) -> pd.Series:
    """Minute census over the day from rows with sim_pacu_start / sim_pacu_end."""
    d = pd.Timestamp(day)
    t0, t1 = d + pd.Timedelta(hours=hours[0]), d + pd.Timedelta(hours=hours[1])
    c = census(stays["sim_pacu_start"], stays["sim_pacu_end"], t0, t1)
    return pd.Series(c, index=pd.date_range(t0, periods=len(c), freq="min"))


def day_view(day, policies=("current", "opt_model"), period: str = "test", cases_res=None,
             tag: str = "", drop_urgent: bool = False) -> dict:
    """Simulated cases and PACU census for one evaluated day. Patients still in PACU from the
    previous day are included (actual stays; without urgent ones when drop_urgent)."""
    from .data import load_cases
    d = pd.Timestamp(day)
    res = _read_cases(period, tag) if cases_res is None else cases_res
    allc = load_cases()
    if drop_urgent:
        allc = allc[~allc["priority"].between(0, 4)]
    carry = allc[allc["has_pacu"] & (allc["day"] < d) & (allc["pacu_end"] > d)]
    carry = carry.rename(columns={"pacu_start": "sim_pacu_start", "pacu_end": "sim_pacu_end"})
    out_cases, cen = [], {}
    for p in policies:
        r = res[(res["policy"] == p) & (res["day"] == d)]
        if r.empty:
            continue
        out_cases.append(r)
        st = pd.concat([r.loc[r["has_pacu"].astype(bool), ["sim_pacu_start", "sim_pacu_end"]],
                        carry[["sim_pacu_start", "sim_pacu_end"]]])
        cen[p] = day_census(st, d)
    return {"cases": pd.concat(out_cases, ignore_index=True) if out_cases else pd.DataFrame(),
            "census": pd.DataFrame(cen)}


def live_day(day, predictions=C.MODEL_PREDICTIONS, params=None, oracle=False, drop_urgent=False) -> dict:
    """Optimise and replay one day now; returns the same structure as day_view plus the plan.
    params: optimiser/replay settings (e.g. {"block_by": "service"}); drop_urgent removes urgent
    (priority 0-4) cases from the day entirely."""
    from .data import day_cases, load_cases, planned_turnover
    from .optimize import background_profile, optimize_day
    from .predictions import load_predictions, oracle_predictions
    from .schedule import current_schedule, merge_params
    from .simulate import simulate_day
    P = merge_params(params)
    cases = load_cases()
    if drop_urgent:
        cases = cases[~cases["priority"].between(0, 4)]
    turn = planned_turnover(cases)
    bg = background_profile(cases, int(P["slot"]))
    preds = load_predictions(predictions, cases)
    dc = day_cases(cases, day)
    cur = current_schedule(day, cases, preds, P)
    opt = optimize_day(dc, oracle_predictions(cases) if oracle else preds,
                       {**P, "pacu_quantile": "pacu_q50"} if oracle else P, bg, turn,
                       policy="oracle" if oracle else "optimized")
    sims = []
    for s in (cur, opt):
        sim = simulate_day(s, dc, P, turn)
        sims.append(sim.merge(s[["case_id", "planned_end", "planned_pacu_start", "planned_pacu_end",
                                 "pred_or_min", "p_pacu", "pred_pacu_min", "block"]], on="case_id", how="left"))
    res = pd.concat(sims, ignore_index=True)
    v = day_view(day, [cur["policy"].iloc[0], opt["policy"].iloc[0]], cases_res=res, drop_urgent=drop_urgent)
    v["solve"] = opt.attrs.get("solve", {})
    v["schedules"] = {"current": cur, "optimized": opt}
    return v


# ---- plotly figures ------------------------------------------------------------------------
def gantt_figure(cases: pd.DataFrame, policy: str, title: str | None = None, show_pacu=True):
    """Rooms x time bars of the simulated OR times (movable cases coloured by expected PACU
    minutes, fixed cases grey); optional thin bars for the PACU stay."""
    import plotly.graph_objects as go
    c = cases[cases["policy"] == policy].copy()
    c = c[c["sim_start"].notna()]
    rooms = sorted(c["room"].unique(), key=lambda r: (len(r), r))
    fig = go.Figure()
    for movable, colr, name in [(True, "#4A90D9", "elective (re-sequenced)"), (False, "#95A5A6", "urgent / fixed")]:
        s = c[c["movable"].astype(bool) == movable]
        if s.empty:
            continue
        dur = (s["sim_end"] - s["sim_start"]).dt.total_seconds() * 1000
        txt = [f"case {i}<br>{a:%H:%M}-{b:%H:%M}" for i, a, b in zip(s["case_id"], s["sim_start"], s["sim_end"])]
        fig.add_bar(y=s["room"], x=dur, base=s["sim_start"], orientation="h", marker_color=colr,
                    name=name, hovertext=txt, hoverinfo="text", width=0.6)
    if show_pacu:
        s = c[c["has_pacu"].astype(bool) & c["sim_pacu_start"].notna()]
        dur = (s["sim_pacu_end"] - s["sim_pacu_start"]).dt.total_seconds() * 1000
        fig.add_bar(y=s["room"], x=dur, base=s["sim_pacu_start"], orientation="h", marker_color="rgba(231,76,60,0.35)",
                    name="PACU stay (from that room)", width=0.18, offset=0.3, hoverinfo="skip")
    fig.update_layout(barmode="overlay", title=title or policy, height=60 + 45 * len(rooms),
                      yaxis=dict(categoryorder="array", categoryarray=rooms[::-1]),
                      xaxis=dict(type="date", tickformat="%H:%M"), margin=dict(t=40, b=20, l=10, r=10),
                      legend=dict(orientation="h"))
    return fig


def census_figure(census_df: pd.DataFrame, title="PACU census", cap: int | None = None):
    import plotly.graph_objects as go
    fig = go.Figure()
    for i, p in enumerate(census_df.columns):
        fig.add_scatter(x=census_df.index, y=census_df[p], mode="lines", line_shape="hv",
                        name=f"{p} (peak {int(census_df[p].max())})", line_color=policy_color(p, i))
    if cap is not None:
        fig.add_hline(y=cap, line_dash="dot", annotation_text=f"{cap} beds")
    fig.update_layout(title=title, yaxis_title="patients in PACU", xaxis=dict(tickformat="%H:%M"),
                      height=360, margin=dict(t=40, b=20, l=10, r=10), legend=dict(orientation="h"))
    return fig


def daily_peaks_figure(days: pd.DataFrame, policies=("current", "opt_model", "oracle")):
    """Distribution of daily peak beds by policy (share of days needing at least k beds)."""
    import plotly.graph_objects as go
    fig = go.Figure()
    for i, p in enumerate(policies):
        pk = days.loc[days["policy"] == p, "peak"]
        if pk.empty:
            continue
        ks = np.arange(pk.min(), pk.max() + 1)
        fig.add_scatter(x=ks, y=[(pk >= k).mean() for k in ks], mode="lines+markers", name=p,
                        line_color=policy_color(p, i))
    fig.update_layout(xaxis_title="beds", yaxis_title="share of days with peak >= beds",
                      yaxis_tickformat=".0%", height=360, margin=dict(t=30, b=20, l=10, r=10))
    return fig

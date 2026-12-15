"""dashboard/page_schedule.py  -  Week calendar of the master surgical schedule and the block view."""

import numpy as np
import pandas as pd
import streamlit as st

import charts
import core

SORTS = {"Date": None, "Largest PACU reduction": ("change", True), "Busiest": ("actual", False)}
NAMES = {"current": "Current practice", "opt_model": "Our model"}


def _move_week(step: int, chron: list):
    i = chron.index(st.session_state["week"])
    st.session_state["week"] = chron[min(max(i + step, 0), len(chron) - 1)]


def _chips(services):
    html = "".join(f"<span class='chip'><i style='background:{core.service_tint(s, .5)};"
                   f"border:1.5px solid {core.service_color(s)}'></i>"
                   f"<b>{s}</b>&nbsp;{core.SERVICE_NAMES.get(s, s)}</span>" for s in services)
    html += (f"<span class='chip'><i style='background:{core.FIXED_COLOR};height:4px;width:16px'></i>"
             "Urgent or other fixed case</span><span class='chip'><b>↻</b>&nbsp;our model changes the order</span>")
    st.markdown(f"<div class='chips'>{html}</div>", unsafe_allow_html=True)


def _hm(t) -> str:
    return "–" if pd.isna(t) else f"{pd.Timestamp(t):%H:%M}"


def render():
    W, B, P, F = core.weeks(), core.blocks(), core.day_peaks(), core.fixed_cases()
    chron = [f"{w:%Y-%m-%d}" for w in W.index]
    st.session_state.setdefault("week", core.OPEN_WEEK if core.OPEN_WEEK in chron else chron[0])

    st.markdown(f"<div class='kicker'>Master surgical schedule{core.DEMO_TAG}</div>", unsafe_allow_html=True)
    st.title("OR schedule and PACU beds", anchor=False,
             help="Each bar is a block: one service's elective list in a room on a day. Our model only changes "
                  "the order of cases inside each block. Click a block to open it.")

    # ── Week controls ───────────────────────────────────────────────────────────
    c_prev, c_week, c_next, c_sort, c_fix = st.columns([0.8, 3.4, 0.8, 1.7, 1.5], vertical_alignment="bottom")
    sort = c_sort.selectbox("Order weeks by", list(SORTS), key="week_sort")
    if SORTS[sort]:
        col, asc = SORTS[sort]
        # full weeks first: a one-day week is not a fair "best" or "busiest" week
        order = W.assign(_partial=W["days"] < 4).sort_values(["_partial", col], ascending=[True, asc])
        opts = [f"{w:%Y-%m-%d}" for w in order.index]
    else:
        opts = chron

    def _label(s):
        r = W.loc[pd.Timestamp(s)]
        return (f"Week of {pd.Timestamp(s):%d %b %Y}  ·  {int(r['days'])} day{'s' if r['days'] > 1 else ''}  ·  "
                f"average PACU peak {r['actual']:.1f} → {r['opt']:.1f}")

    c_prev.button("‹ Previous", on_click=_move_week, args=(-1, chron), width="stretch")
    week = c_week.selectbox("Week", opts, key="week", format_func=_label)
    c_next.button("Next ›", on_click=_move_week, args=(1, chron), width="stretch")
    show_fixed = c_fix.toggle("Show urgent cases", value=True)

    w0 = pd.Timestamp(week)
    days = [w0 + pd.Timedelta(days=i) for i in range(5)]
    wb = B[B["day"].isin(days)].reset_index(drop=True)
    wf = F[F["day"].isin(days)]
    peaks = {d: (int(P.loc[d, "actual"]), int(P.loc[d, "opt_model"])) for d in days if d in P.index}
    wr = W.loc[w0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Elective blocks this week", f"{len(wb)}",
              help="Runs of one service's elective cases in a room-day.")
    m2.metric("Blocks our model reorders", f"{int(wb['reordered'].sum())}",
              help="The other blocks keep their order; their times can still move a little when an "
                   "earlier block in the same room changes.")
    m3.metric("Average daily PACU peak", f"{wr['actual']:.1f} → {wr['opt']:.1f}",
              delta=f"{wr['change']:+.1f} beds", delta_color="inverse",
              help="Most patients in PACU at the same time, averaged over the week's days: as it happened → "
                   "with our model's order, replayed with the same actual durations and PACU stays.")
    m4.metric("Highest PACU peak this week", f"{int(wr['actual_max'])} → {int(wr['opt_max'])}",
              help="As it happened → with our model's order.")

    # ── Calendar ────────────────────────────────────────────────────────────────
    _chips(wb["service"].value_counts().index.tolist())
    ids = wb["block_id"].tolist()
    if st.session_state.get("block") not in ids and ids:
        best = min((d for d in days if d in peaks), key=lambda d: peaks[d][1] - peaks[d][0], default=days[0])
        cand = wb[(wb["day"] == best) & wb["reordered"]]
        cand = cand if len(cand) else wb
        st.session_state["block"] = cand.sort_values(["n_pacu", "n_cases"], ascending=False)["block_id"].iloc[0]
    fig = charts.calendar_figure(wb, wf, days, peaks, st.session_state.get("block"), show_fixed)
    ev = st.plotly_chart(fig, key=f"cal_{week}", on_select="rerun", selection_mode="points",
                         config=charts.CONFIG, width="stretch")
    hit = [p for p in (ev.selection.points if ev else []) if p.get("curve_number") == 0]
    if hit:
        sig = (week, hit[0]["point_index"])
        if st.session_state.get("_last_click") != sig:
            st.session_state["_last_click"] = sig
            new = ids[hit[0]["point_index"]]
            if new != st.session_state.get("block"):
                st.session_state["block"] = new
                st.rerun()
    else:
        st.session_state["_last_click"] = None
    if not ids:
        st.info("No elective blocks this week.")
        return

    # ── Block view ──────────────────────────────────────────────────────────────
    st.divider()
    bi = wb.set_index("block_id")

    def _blabel(b):
        r = bi.loc[b]
        return (f"{r['day']:%a %d %b}  ·  {r['room'].replace('OR ', '')}  ·  {r['service']}  ·  "
                f"{r['n_cases']} case{'s' if r['n_cases'] > 1 else ''}{'  ·  ↻ reordered' if r['reordered'] else ''}")

    st.selectbox("Block", ids, key="block", format_func=_blabel)
    bid = st.session_state["block"]
    r = bi.loc[bid]
    df = core.block_cases(bid)
    day = r["day"]
    color = core.service_color(r["service"])
    pill = (f"<span class='pill' style='background:rgba(230,126,34,.16);color:#f0a35e'>↻ our model changes the order</span>"
            if r["reordered"] else
            "<span class='pill' style='background:rgba(255,255,255,.07);color:#aab3c0'>our model keeps the order</span>")
    st.markdown(
        f"<div class='blockhead' style='--c:{color}'><div class='t'>{core.SERVICE_NAMES.get(r['service'], r['service'])}"
        f" · {r['room']} · {day:%A %d %B %Y}{pill}</div>"
        f"<div class='s'>Booked {_hm(r['booked_start'])}–{_hm(r['booked_end'])} · {r['n_cases']} case"
        f"{'s' if r['n_cases'] > 1 else ''}, {r['n_pacu']} to PACU · surgeon{'s' if r['n_surgeons'] > 1 else ''} "
        f"{r['surgeons']}</div></div>", unsafe_allow_html=True)

    act_order = " ".join(df.sort_values("act_pos")["case"])
    opt_order = " ".join(df.sort_values("opt_pos")["case"])
    bc = pd.DataFrame({"current": core.minute_census(df["act_pacu_start"], df["act_pacu_end"], day),
                       "opt_model": core.minute_census(df["opt_pacu_start"], df["opt_pacu_end"], day)},
                      index=pd.date_range(day, periods=1440, freq="min"))
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f"<div class='card'><div style='font-size:.875rem;color:#aab3c0'>Order of cases</div>"
                f"<div style='font-size:1.2rem;margin-top:.35rem;color:#8fbbe8'>Happened <span class='order'><b>{act_order}</b></span>"
                f"</div><div style='font-size:1.2rem;color:#f0a35e'>Our model <span class='order'><b>{opt_order}</b>"
                f"</span></div></div>", unsafe_allow_html=True)
    k2.metric("Block's patients in PACU at once", f"{int(bc['current'].max())} → {int(bc['opt_model'].max())}",
              help="Most patients from this block in PACU at the same time: as it happened → our model.")
    if day in P.index:
        k3.metric("Day's PACU peak (all patients)", f"{int(P.loc[day, 'actual'])} → {int(P.loc[day, 'opt_model'])}",
                  delta=f"{int(P.loc[day, 'opt_model'] - P.loc[day, 'actual']):+d} beds", delta_color="inverse",
                  help="Every block of the day changes together, and urgent patients count too.")
    k4.metric("Block's last patient leaves the OR", f"{_hm(df['act_end'].max())} → {_hm(df['opt_end'].max())}",
              help="As it happened → our model's order replayed with the same actual durations.")

    st.plotly_chart(charts.block_gantt(df), config=charts.CONFIG, width="stretch", key="gantt")

    cen = core.day_census(day, ("actual", "opt_model")).rename(columns={"actual": "current"})
    st.plotly_chart(charts.day_census_figure(cen, bc, NAMES), config=charts.CONFIG, width="stretch", key="census")

    st.markdown("##### Cases in this block")
    t = pd.DataFrame({
        "Case": df["case"], "Procedure": df["procedure"], "Surgeon": df["surgeon"],
        "Booked position": df["booked_pos"], "Our model's position": df["opt_pos"],
        "Booked OR min": df["book_min"], "Predicted OR min": df["pred_or_min"].round(),
        "Actual OR min": df["or_min"], "Chance of PACU": (df["p_pacu"] * 100).round(),
        "Predicted PACU min": df["pred_pacu_min"].round(), "Actual PACU min": df["pacu_min"],
    })
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "Chance of PACU": st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100),
        "Predicted PACU min": st.column_config.NumberColumn(help="Predicted PACU stay if the patient goes to PACU"),
        "Actual PACU min": st.column_config.NumberColumn(help="Empty: the patient did not go to PACU"),
    })

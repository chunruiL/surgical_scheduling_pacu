"""dashboard/charts.py  -  Plotly figures for the PACU scheduling dashboard."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import core

# Dark theme (see core.py): light inks on a see-through background, faint grid.
INK, INK2, INK3 = "#e6e8eb", "#9aa3ad", "#6b7380"
GRID, AXIS, ZERO = "rgba(255,255,255,0.07)", "rgba(255,255,255,0.16)", "rgba(255,255,255,0.32)"
CLEAR = "rgba(0,0,0,0)"
FONT = dict(family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif",
            size=13, color=INK)
DAY_START, DAY_END = 7.0, 19.0          # hours shown in each calendar day column
SPAN = 0.94                             # share of a day column used by its time axis
CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
          "toImageButtonOptions": {"scale": 2}}


def _base(fig, height, **kw):
    kw.setdefault("margin", dict(l=10, r=10, t=36, b=10))
    kw.setdefault("legend", dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK)))
    fig.update_layout(height=height, font=FONT, paper_bgcolor=CLEAR, plot_bgcolor=CLEAR,
                      hoverlabel=dict(font=dict(family=FONT["family"], size=12, color=INK), bgcolor="#1a2133",
                                      bordercolor="rgba(74,144,217,0.45)"), **kw)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=AXIS, tickfont=dict(color=INK2),
                     title_font=dict(color=INK2, size=12))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=AXIS, tickfont=dict(color=INK2),
                     title_font=dict(color=INK2, size=12))
    return fig


def _hours(ts, days) -> np.ndarray:
    return ((pd.to_datetime(pd.Series(ts)).to_numpy() - pd.to_datetime(pd.Series(days)).to_numpy())
            / np.timedelta64(1, "h")).astype(float)


def _xpos(day_idx, hours):
    """Calendar x of a time of day inside day column `day_idx` (columns are 1 wide)."""
    h = np.clip(hours, DAY_START, DAY_END)
    return day_idx + (1 - SPAN) / 2 + (h - DAY_START) / (DAY_END - DAY_START) * SPAN


# ── Calendar (master surgical schedule) ────────────────────────────────────────
def calendar_figure(wb: pd.DataFrame, wf: pd.DataFrame, days: list, peaks: dict, selected: str | None,
                    show_fixed: bool = True):
    """Rooms x weekdays. Each elective block is a bar over its booked window, coloured and
    labelled by service; ↻ marks blocks our model reorders. Thin grey bars under them: urgent and
    other fixed cases at the times they used the room. Trace 0 holds the blocks in the order of
    `wb`, so a click's point index is a row of `wb`."""
    rooms = core.ROOMS
    di = {pd.Timestamp(d): i for i, d in enumerate(days)}
    ypos = {r: k for k, r in enumerate(rooms)}
    fig = go.Figure()

    if len(wb):
        col = wb["day"].map(di).to_numpy()
        x0 = _xpos(col, _hours(wb["booked_start"], wb["day"]))
        x1 = _xpos(col, _hours(wb["booked_end"], wb["day"]))
        sel = wb["block_id"].eq(selected).to_numpy() if selected else np.zeros(len(wb), bool)
        text = [f"<b>{core.SERVICE_SHORT.get(s, s)}</b> {n}{' ↻' if r else ''}"
                for s, n, r in zip(wb["service"], wb["n_cases"], wb["reordered"])]
        hover = [
            f"<b>{core.SERVICE_NAMES.get(s, s)}</b> · {room.replace('OR ', '')} · {d:%a %d %b}<br>"
            f"Booked {a:%H:%M}–{b:%H:%M} · happened {aa:%H:%M}–{bb:%H:%M}<br>"
            f"{n} case{'s' if n > 1 else ''}, {p} to PACU · surgeon{'s' if k > 1 else ''} {sg}<br>"
            f"{'<b>Our model changes the order</b>' if r else 'Our model keeps the order'}"
            f"<br><span style='color:{INK2}'>Click to open</span>"
            for s, room, d, a, b, aa, bb, n, p, k, sg, r in zip(
                wb["service"], wb["room"], wb["day"], wb["booked_start"], wb["booked_end"], wb["actual_start"],
                wb["actual_end"], wb["n_cases"], wb["n_pacu"], wb["n_surgeons"], wb["surgeons"], wb["reordered"])]
        fig.add_bar(
            y=[ypos[r] for r in wb["room"]], x=x1 - x0, base=x0, orientation="h", width=0.6,
            marker=dict(color=[core.service_tint(s, core.BLOCK_TINT_SELECTED if k else core.BLOCK_TINT)
                               for s, k in zip(wb["service"], sel)], cornerradius=5,
                        line=dict(color=np.where(sel, "#ffffff", [core.service_color(s) for s in wb["service"]]),
                                  width=np.where(sel, 2.5, 1.2))),
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            text=text, textposition="inside", insidetextanchor="middle", constraintext="both", textangle=0,
            textfont=dict(color="#eef0f2", size=12),
            hovertext=hover, hoverinfo="text", showlegend=False)
    else:
        fig.add_bar(x=[], y=[], orientation="h", showlegend=False)

    if show_fixed and len(wf):
        col = wf["day"].map(di).to_numpy()
        fx0 = _xpos(col, _hours(wf["enter"], wf["day"]))
        fx1 = _xpos(col, _hours(wf["exit"], wf["day"]))
        keep = fx1 > fx0
        g = wf[keep]
        fig.add_bar(
            y=[ypos[r] + 0.39 for r in g["room"]], x=(fx1 - fx0)[keep], base=fx0[keep], orientation="h",
            width=0.1, marker=dict(color=core.FIXED_COLOR, line=dict(width=0)), showlegend=False,
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            hovertext=[f"<b>{'Urgent' if u else 'Fixed'} case</b> (stays where it happened)<br>"
                       f"{a:%H:%M}–{b:%H:%M} · {core.SERVICE_NAMES.get(s, s)}"
                       + (f" · priority {int(p)}" if p == p else "")
                       for u, p, a, b, s in zip(g["urgent"], g["priority"], g["enter"], g["exit"], g["service"])],
            hoverinfo="text")

    n = len(rooms)
    for d, i in di.items():
        fig.add_shape(type="rect", x0=i + 0.006, x1=i + 0.994, y0=-0.5, y1=n - 0.42,
                      fillcolor="rgba(255,255,255,0.025)", line=dict(color="rgba(255,255,255,0.07)", width=1),
                      layer="below")
        for h in (8, 10, 12, 14, 16, 18):
            x = _xpos(i, h)
            fig.add_shape(type="line", x0=x, x1=x, y0=-0.5, y1=n - 0.42, layer="below",
                          line=dict(color="rgba(255,255,255,0.11)" if h == 12 else "rgba(255,255,255,0.05)",
                                    width=1, dash="dot" if h != 12 else "solid"))
        for h in (8, 12, 16):
            fig.add_annotation(x=_xpos(i, h), y=n - 0.42, yanchor="top", text=f"{h:02d}:00", showarrow=False,
                               font=dict(size=10, color=INK3))
        pa, po = peaks.get(d, (None, None))
        if pa is None:
            fig.add_annotation(x=i + 0.5, y=n / 2 - 0.5, text="No elective list", showarrow=False,
                               font=dict(size=12, color=INK3))
            continue
        tone = core.BETTER if po < pa else (core.WORSE if po > pa else INK2)
        fig.add_annotation(x=i + 0.5, y=-0.72, showarrow=False, font=dict(size=12, color=INK2),
                           text=f"PACU peak  {pa} → <b><span style='color:{tone}'>{po}</span></b>")
    fig.update_xaxes(range=[0, len(days)], tickvals=[i + 0.5 for i in range(len(days))],
                     ticktext=[f"<b>{pd.Timestamp(d):%A}</b>  {pd.Timestamp(d):%d %b}" for d in days],
                     side="top", tickfont=dict(size=13, color=INK), fixedrange=True, showline=False, ticks="")
    fig.update_yaxes(tickvals=list(range(n)), ticktext=[f"<b>{r.replace('OR ', '')}</b>" for r in rooms],
                     range=[n - 0.05, -1.0], showgrid=False, fixedrange=True, showline=False,
                     tickfont=dict(size=12, color=INK))
    return _base(fig, 120 + 62 * n, margin=dict(l=10, r=10, t=34, b=4), barmode="overlay", bargap=0,
                 dragmode=False, clickmode="event+select", uniformtext=dict(minsize=9, mode="hide"),
                 showlegend=False)


# ── Block view ──────────────────────────────────────────────────────────────────
def block_gantt(df: pd.DataFrame):
    """Two stacked timelines of one block's cases: what happened (actual order and times) and our
    model's order replayed with the same actual durations. Bars = OR time coloured by surgeon,
    thin red bars = PACU stays; rows are in each schedule's own order, letters follow the cases."""
    surgeons = list(dict.fromkeys(df["surgeon"]))
    scol = {s: core.SURGEON_COLORS[i % len(core.SURGEON_COLORS)] for i, s in enumerate(surgeons)}
    panels = [("act", "act_pos", "Current practice: what happened"),
              ("opt", "opt_pos", "Our model: its order, replayed with the same actual durations")]
    n = len(df)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14 if n < 4 else 0.09,
                        subplot_titles=[p[2] for p in panels])
    shown = set()
    for r, (k, pos, _) in enumerate(panels, start=1):
        d = df.sort_values(pos).reset_index(drop=True)
        lab = [f"<b>{c}</b>  {p[:30]}{'…' if len(p) > 30 else ''}" for c, p in zip(d["case"], d["procedure"])]
        for sg in surgeons:
            g = d[d["surgeon"] == sg]
            if g.empty:
                continue
            dur = (g[f"{k}_end"] - g[f"{k}_start"]).dt.total_seconds() * 1000
            fig.add_bar(y=g.index, x=dur, base=g[f"{k}_start"], orientation="h", width=0.52, row=r, col=1,
                        marker=dict(color=scol[sg], line=dict(width=0), cornerradius=4),
                        name=f"Surgeon {sg}", legendgroup=f"s{sg}", showlegend=sg not in shown,
                        text=g["case"], textposition="inside", insidetextanchor="start",
                        textfont=dict(color="#111418", size=11),
                        hovertext=[f"<b>{c} · {p}</b><br>Surgeon {sg}<br>In the OR {a:%H:%M}–{b:%H:%M} "
                                   f"({(b - a).total_seconds() / 60:.0f} min)"
                                   for c, p, a, b in zip(g["case"], g["procedure"], g[f"{k}_start"], g[f"{k}_end"])],
                        hoverinfo="text")
            shown.add(sg)
        p = d[d[f"{k}_pacu_start"].notna()]
        dur = (p[f"{k}_pacu_end"] - p[f"{k}_pacu_start"]).dt.total_seconds() * 1000
        fig.add_bar(y=p.index + 0.36, x=dur, base=p[f"{k}_pacu_start"], orientation="h", width=0.16, row=r, col=1,
                    marker=dict(color=core.rgba(core.PACU_COLOR, 0.85), line=dict(width=0)), name="In PACU",
                    legendgroup="pacu", showlegend=r == 1,
                    hovertext=[f"<b>{c} · {q}</b><br>In PACU {a:%H:%M}–{b:%H:%M} ({(b - a).total_seconds() / 60:.0f} min)"
                               for c, q, a, b in zip(p["case"], p["procedure"], p[f"{k}_pacu_start"], p[f"{k}_pacu_end"])],
                    hoverinfo="text")
        fig.update_yaxes(tickvals=list(range(n)), ticktext=lab, range=[n - 0.35, -0.6], showgrid=False,
                         row=r, col=1, tickfont=dict(size=12, color=INK))
    t = pd.concat([df[c] for c in ("act_start", "opt_start", "act_end", "opt_end", "act_pacu_end", "opt_pacu_end")])
    lo, hi = t.min().floor("h"), t.max().ceil("h")
    fig.update_xaxes(type="date", tickformat="%H:%M", range=[lo - pd.Timedelta(minutes=15), hi],
                     showgrid=True, gridcolor=GRID, dtick=3600 * 1000)
    for a in fig.layout.annotations:
        a.font = dict(size=13, color=INK)
        a.xanchor, a.x = "left", 0
    return _base(fig, 150 + 2 * 40 * n, barmode="overlay", margin=dict(l=10, r=10, t=60, b=10),
                 legend=dict(orientation="h", yanchor="bottom", y=1.07, x=0, font=dict(color=INK)))


def day_census_figure(cen: pd.DataFrame, block_cen: pd.DataFrame, names: dict):
    """Top: all patients in PACU through the day, per schedule. Bottom: patients from the
    selected block only."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.66, 0.34], vertical_spacing=0.12,
                        subplot_titles=["All patients in PACU", "Patients from this block"])
    for p in cen.columns:
        v, c = cen[p].to_numpy(), core.POLICY_COLORS[p]
        fig.add_scatter(x=cen.index, y=v, mode="lines", line=dict(color=c, width=2.2, shape="hv"),
                        name=f"{names[p]} · peak {int(v.max())}", legendgroup=p, row=1, col=1,
                        hovertemplate=names[p] + " · %{x|%H:%M}: %{y} patients<extra></extra>")
        t = int(np.argmax(v))
        fig.add_scatter(x=[cen.index[t]], y=[int(v.max())], mode="markers", showlegend=False, hoverinfo="skip",
                        marker=dict(size=10, color=c, line=dict(color=core.BG, width=2)), row=1, col=1)
    for p in block_cen.columns:
        c = core.POLICY_COLORS[p]
        fig.add_scatter(x=block_cen.index, y=block_cen[p], mode="lines", showlegend=False, legendgroup=p,
                        line=dict(color=c, width=2, shape="hv"), fill="tozeroy", fillcolor=core.rgba(c, 0.16),
                        hovertemplate=names[p] + " · %{x|%H:%M}: %{y} from this block<extra></extra>", row=2, col=1)
    d0 = cen.index[0]
    fig.update_xaxes(range=[d0 + pd.Timedelta(hours=7), d0 + pd.Timedelta(hours=23)], tickformat="%H:%M",
                     dtick=2 * 3600 * 1000, showgrid=True, gridcolor=GRID)
    fig.update_yaxes(rangemode="tozero", dtick=2, row=1, col=1)
    fig.update_yaxes(rangemode="tozero", dtick=1, row=2, col=1)
    for a in fig.layout.annotations:
        a.font = dict(size=13, color=INK)
        a.xanchor, a.x = "left", 0
    return _base(fig, 440, margin=dict(l=10, r=10, t=64, b=10),
                 legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0, font=dict(color=INK)))


# ── Metrics ─────────────────────────────────────────────────────────────────────
def effect_figure(rows: pd.DataFrame, names: dict):
    """rows: index = policy; columns mean, lo, hi (change in average daily peak vs current)."""
    fig = go.Figure(go.Bar(
        y=[names[p] for p in rows.index], x=rows["mean"], orientation="h", width=0.6,
        marker=dict(color=[core.POLICY_COLORS[p] for p in rows.index], line=dict(width=0), cornerradius=4),
        error_x=dict(type="data", symmetric=False, array=rows["hi"] - rows["mean"],
                     arrayminus=rows["mean"] - rows["lo"], color=INK2, thickness=1.5, width=5),
        hovertemplate="<b>%{y}</b><br>%{x:+.2f} beds vs current practice<extra></extra>"))
    for p, (m, lo) in zip(rows.index, rows[["mean", "lo"]].to_numpy()):     # value just past the whisker
        fig.add_annotation(x=min(m, lo if lo == lo else m, 0), y=names[p], xanchor="right", xshift=-6,
                           showarrow=False, text=f"<b>{m:+.2f}</b>", font=dict(size=12, color=INK))
    fig.add_vline(x=0, line=dict(color=ZERO, width=1))
    lo = float(np.nanmin(rows["lo"].fillna(rows["mean"])))
    fig.update_xaxes(range=[min(lo, 0) * 1.25 - 0.05, max(float(np.nanmax(rows["hi"].fillna(0))), 0) + 0.08])
    fig.update_xaxes(title="Change in average daily PACU peak (beds), with 95% interval", showgrid=True,
                     gridcolor=GRID)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
    return _base(fig, 80 + 48 * len(rows), showlegend=False, margin=dict(l=10, r=20, t=10, b=10))


def coverage_figure(peaks: dict, names: dict):
    """Share of days whose PACU peak fits in B beds; open circles = beds for 95% of days."""
    fig = go.Figure()
    allv = np.concatenate([np.asarray(v) for v in peaks.values()])
    ks = np.arange(max(int(allv.min()), 1), int(allv.max()) + 1)
    for p, v in peaks.items():
        v, c = np.asarray(v), core.POLICY_COLORS[p]
        fig.add_scatter(x=ks, y=[(v <= k).mean() for k in ks], mode="lines+markers", name=names[p],
                        line=dict(color=c, width=2.5, shape="hv"), marker=dict(size=7),
                        customdata=np.c_[[int((v <= k).sum()) for k in ks]],
                        hovertemplate=names[p] + ": fits in %{x} beds on %{customdata[0]} days (%{y:.0%})<extra></extra>")
        b = core.beds_95(v)
        fig.add_scatter(x=[b], y=[(v <= b).mean()], mode="markers", showlegend=False, hoverinfo="skip",
                        marker=dict(size=16, symbol="circle-open", color=c, line=dict(width=2.5)))
    fig.add_hline(y=0.95, line=dict(color=ZERO, dash="dot", width=1), annotation_text="95% of days",
                  annotation_position="bottom right", annotation_font=dict(color=INK2, size=11))
    fig.update_xaxes(title="Beds available", dtick=1, showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title="Share of days the peak fits", tickformat=".0%", range=[0, 1.04])
    return _base(fig, 380, legend=dict(orientation="v", x=0.02, y=0.98, yanchor="top",
                                       bgcolor="rgba(14,17,23,0.8)", font=dict(color=INK)))


def tod_figure(prof: pd.DataFrame, names: dict):
    fig = go.Figure()
    for p in prof.columns:
        fig.add_scatter(x=prof.index, y=prof[p], mode="lines", name=names[p],
                        line=dict(color=core.POLICY_COLORS[p], width=2.5),
                        hovertemplate=names[p] + " · %{x|%H:%M}: %{y:.2f} patients on average<extra></extra>")
    d0 = prof.index[0].normalize()
    fig.update_xaxes(tickformat="%H:%M", dtick=2 * 3600 * 1000, range=[d0 + pd.Timedelta(hours=7),
                                                                       d0 + pd.Timedelta(hours=23)])
    fig.update_yaxes(title="Patients in PACU (average over days)", rangemode="tozero")
    return _base(fig, 380, hovermode="x unified")


def busyness_figure(t: pd.DataFrame):
    """t: index = band label; columns mean, lo, hi, n (change in daily peak by how busy the day was)."""
    fig = go.Figure(go.Bar(
        x=t.index, y=t["mean"], width=0.55, marker=dict(color=core.POLICY_COLORS["opt_model"], cornerradius=4),
        error_y=dict(type="data", symmetric=False, array=t["hi"] - t["mean"], arrayminus=t["mean"] - t["lo"],
                     color=INK2, thickness=1.5, width=5),
        customdata=np.c_[t["n"]],
        hovertemplate="Days with a peak of %{x} beds (current practice): %{customdata[0]}<br>"
                      "Average change: %{y:+.2f} beds<extra></extra>"))
    for x, (m, lo, n) in zip(t.index, t[["mean", "lo", "n"]].to_numpy()):
        fig.add_annotation(x=x, y=min(lo, m) if lo == lo else m, yshift=-4, yanchor="top", showarrow=False,
                           text=f"<b>{m:+.2f}</b><br><span style='font-size:11px;color:{INK2}'>{int(n)} days</span>",
                           font=dict(size=12, color=INK))
    fig.add_hline(y=0, line=dict(color=ZERO, width=1))
    lo = np.nanmin(t["lo"].fillna(t["mean"]))
    fig.update_xaxes(title="PACU peak under current practice (beds)", type="category")
    fig.update_yaxes(title="Change with our model (beds)", range=[lo * 1.45 - 0.1, 0.25])
    return _base(fig, 380, showlegend=False)


def monthly_figure(m: pd.DataFrame, names: dict):
    fig = go.Figure()
    for p in m.columns:
        fig.add_scatter(x=m.index, y=m[p], mode="lines+markers", name=names[p],
                        line=dict(color=core.POLICY_COLORS[p], width=2.5), marker=dict(size=7),
                        hovertemplate=names[p] + " · %{x|%b %Y}: %{y:.2f} beds<extra></extra>")
    fig.update_xaxes(dtick="M1", tickformat="%b<br>%Y")
    fig.update_yaxes(title="Average daily PACU peak (beds)")
    return _base(fig, 360, hovermode="x unified")


def change_calendar(d: pd.DataFrame, base: str, alt: str, names: dict):
    """Calendar heatmap of the test period (weeks across, weekdays down): change in the daily
    PACU peak, alt minus base. Green = fewer beds needed, red = more, dark = the same."""
    d = d[[base, alt]].dropna().copy()
    d["week"] = d.index - pd.to_timedelta(d.index.dayofweek, unit="D")
    d["chg"] = d[alt] - d[base]
    weeks = sorted(d["week"].unique())
    wi = {w: i for i, w in enumerate(weeks)}
    z = np.full((5, len(weeks)), np.nan)
    txt = np.full((5, len(weeks)), "", dtype=object)
    for day, r in d.iterrows():
        if day.dayofweek > 4:
            continue
        z[day.dayofweek, wi[r["week"]]] = r["chg"]
        txt[day.dayofweek, wi[r["week"]]] = (f"<b>{day:%a %d %b %Y}</b><br>{names[base]}: {int(r[base])} beds"
                                             f"<br>{names[alt]}: {int(r[alt])} beds ({int(r['chg']):+d})")
    zmax = max(1, int(np.nanmax(np.abs(z))))
    fig = go.Figure(go.Heatmap(
        z=z, x=weeks, y=["Mon", "Tue", "Wed", "Thu", "Fri"], zmin=-zmax, zmax=zmax, xgap=2, ygap=2,
        colorscale=[[0, core.BETTER], [0.5, "#252b37"], [1, core.WORSE]], text=txt,
        hovertemplate="%{text}<extra></extra>", hoverongaps=False,
        colorbar=dict(title=dict(text="Change in<br>peak (beds)", font=dict(size=11, color=INK2)), thickness=10,
                      len=1, tickvals=list(range(-zmax, zmax + 1, 1 if zmax <= 3 else 2)), tickfont=dict(color=INK2))))
    fig.update_xaxes(tickformat="%b<br>%Y", dtick="M1", showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
    return _base(fig, 230, margin=dict(l=10, r=10, t=10, b=10))

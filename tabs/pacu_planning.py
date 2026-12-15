"""
tabs/pacu_planning.py  —  PACU Planning tab

What happens if each case's PACU stay is planned with the model's
prediction instead of the procedure's historical median? Computed from
demo/results/predictor_summary.pkl: the model applied to made-up cases (bay-hours per 100 cases).

  Under-planned minutes: the patient stays past the planned time, so the bay is
                         not free when expected (next patient may wait in the OR).
  Over-planned minutes:  the bay is held for a patient who has already left
                         (idle capacity).
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_BLUE, _GREY, _GREEN, _RED = "#4A90D9", "#95A5A6", "#27AE60", "#E74C3C"
PLANS = {"Procedure median": "benchmark", "Model": "model"}


def _layout(fig, height=420, **kw):
    fig.update_layout(height=height, margin=dict(t=40, b=20, l=10, r=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend_title_text="", **kw)
    return fig


def render(demo_summary):
    st.subheader("PACU Planning Impact")
    st.caption(
        "The model applied to **made-up cases** (see `demo/make_demo.py`). Hours are per 100 cases. "
        "Each case's PACU stay is planned with either the procedure's historical median "
        "or the model's prediction, and compared with what happened to the case."
    )

    totals = {name: pd.Series(dict(zip(["under_h", "over_h"], demo_summary["planning"][key])))
              for name, key in PLANS.items()}
    b, m = totals["Procedure median"], totals["Model"]
    b_tot, m_tot = b.sum(), m.sum()

    # ── Summary metrics ───────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    c1.metric("Mis-planned bay-hours, procedure median", f"{b_tot:,.0f} h",
              help="Under-planned + over-planned hours, per 100 cases.")
    c2.metric("Mis-planned bay-hours, model", f"{m_tot:,.0f} h")
    c3.metric("Change with the model", f"{m_tot - b_tot:+,.0f} h",
              delta=f"{(m_tot / b_tot - 1) * 100:+.1f}%", delta_color="inverse")

    c4, c5, _ = st.columns(3)
    c4.metric("Under-planned hours (stayed longer)", f"{m['under_h']:,.0f} h",
              delta=f"{m['under_h'] - b['under_h']:+,.0f} h vs median", delta_color="inverse")
    c5.metric("Over-planned hours (bay held idle)", f"{m['over_h']:,.0f} h",
              delta=f"{m['over_h'] - b['over_h']:+,.0f} h vs median", delta_color="inverse")
    st.divider()

    # ── Under vs over, both plans ─────────────────────────────────────────────
    st.markdown("#### Under- and Over-Planned Bay-Hours")
    split = pd.DataFrame([
        {"Plan": name, "Type": label, "Hours": t[key]}
        for name, t in totals.items()
        for key, label in [("under_h", "Under-planned (stayed longer)"),
                           ("over_h", "Over-planned (bay held idle)")]
    ])
    fig1 = px.bar(split, x="Type", y="Hours", color="Plan", barmode="group",
                  text_auto=",.0f",
                  color_discrete_map={"Procedure median": _GREY, "Model": _BLUE})
    st.plotly_chart(_layout(fig1, 380, yaxis_title="Bay-hours per 100 cases", xaxis_title=""),
                    use_container_width=True)
    st.caption("Under-planning delays the next patient's PACU admission (and can hold the "
               "OR); over-planning leaves a staffed bay empty.")

    # ── By specialty ──────────────────────────────────────────────────────────
    sp = demo_summary["by_specialty"]
    by_spec = pd.DataFrame({"Specialty": sp["specialty"]})
    for name, key in PLANS.items():
        by_spec[name] = sp[f"under_h_{key}"] + sp[f"over_h_{key}"]
    by_spec = by_spec.sort_values("Procedure median", ascending=False)
    by_spec["Change"] = by_spec["Model"] - by_spec["Procedure median"]

    st.markdown("#### Mis-Planned Bay-Hours by Specialty")
    st.caption(f"Per 100 cases of the specialty. Specialties with fewer than {demo_summary['min_group']} "
               "cases are not shown.")
    long = by_spec.melt(id_vars=["Specialty"], value_vars=list(PLANS),
                        var_name="Plan", value_name="Bay-hours")
    fig2 = px.bar(long, x="Specialty", y="Bay-hours", color="Plan", barmode="group",
                  color_discrete_map={"Procedure median": _GREY, "Model": _BLUE})
    st.plotly_chart(_layout(fig2, xaxis=dict(tickangle=-20), xaxis_title=""),
                    use_container_width=True)

    st.markdown("#### Change in Mis-Planned Bay-Hours with the Model")
    st.caption("Model minus procedure median, per specialty. "
               "Green = the model plans better · Red = the model plans worse")
    fig3 = go.Figure(go.Bar(
        x=by_spec["Specialty"], y=by_spec["Change"],
        marker_color=[_GREEN if v <= 0 else _RED for v in by_spec["Change"]],
        text=[f"{v:+,.0f} h" for v in by_spec["Change"]], textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{x}</b><br>Change: %{y:+,.1f} bay-hours<extra></extra>",
    ))
    fig3.add_hline(y=0, line_color=_GREY, line_width=1)
    st.plotly_chart(_layout(fig3, xaxis=dict(tickangle=-20), yaxis_title="Bay-hours"),
                    use_container_width=True)

    st.markdown("#### Specialty Breakdown")
    table = by_spec.rename(columns={"Procedure median": "Procedure median (h)",
                                    "Model": "Model (h)", "Change": "Change (h)"})
    st.dataframe(table.style.format({"Procedure median (h)": "{:,.1f}", "Model (h)": "{:,.1f}",
                                     "Change (h)": "{:+,.1f}"}),
                 use_container_width=True, hide_index=True)
    st.info("Hours are not converted to dollars: that needs PACU cost rates, such as "
            "nursing cost per bay-hour and the cost of holding a patient in the OR.")

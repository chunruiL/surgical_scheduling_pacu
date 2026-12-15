"""
tabs/model_performance.py  —  ML Analysis tab

The scores and the model comparison come from training (models/model_stats.pkl, model_comparison.pkl).
The charts of cases show the model applied to made-up cases (demo/results/predictor_summary.pkl).
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_BLUE, _GREY, _RED = "#4A90D9", "#95A5A6", "#E74C3C"


MADE_UP = ("The model applied to made-up cases (see `demo/make_demo.py`): it shows "
           "what the page reports, not how accurate the model is.")


def render(model_stats, demo_summary, comparison, importance_df):
    st.subheader("Performance Metrics")
    st.caption(f"Chosen model: **{model_stats['model_name']}** · scored on "
               "later cases, none used in training")
    c1, c2, c3 = st.columns(3)
    c1.metric("R² Score", f"{model_stats['r2']:.3f}", help="Closer to 1.0 is better.")
    c2.metric("RMSE", f"{model_stats['rmse']:.1f} min", help="Root Mean Squared Error.")
    c3.metric("MAE", f"{model_stats['mae']:.1f} min", help="Mean Absolute Error.")

    st.divider()

    # ── Models compared ───────────────────────────────────────────────────────
    st.subheader("Models Compared")
    st.caption(
        f"Every candidate was scored with {model_stats['cv_folds']}-fold cross-validation on "
        "the training cases; the lowest cross-validated MAE was chosen. Test scores (later "
        "cases) are shown for reference only."
    )
    # A candidate worse than predicting the average (negative R²) failed to fit;
    # keep it in the table but out of the chart so it doesn't squash the scale.
    failed = comparison[comparison["cv_r2"] < 0]
    comp = comparison[comparison["cv_r2"] >= 0].copy()
    comp["Role"] = np.where(comp["model"] == "Benchmark", "Benchmark",
                            np.where(comp["candidate"] == model_stats["model_name"],
                                     "Chosen", "Other"))
    comp = comp.sort_values("cv_mae", ascending=False)
    fig0 = px.bar(
        comp, x="cv_mae", y="candidate", orientation="h", color="Role",
        color_discrete_map={"Chosen": _RED, "Benchmark": _GREY, "Other": _BLUE},
        text_auto=".2f",
        labels={"cv_mae": "Cross-validated MAE (min)", "candidate": ""},
    )
    lo, hi = comp["cv_mae"].min(), comp["cv_mae"].max()
    fig0.update_traces(textposition="outside", cliponaxis=False)
    fig0.update_layout(height=max(380, len(comp) * 26), margin=dict(t=20, b=20),
                       xaxis=dict(range=[lo - (hi - lo) * 0.6, hi + (hi - lo) * 0.25]),
                       legend_title_text="",
                       legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
                       # best at the top (colour groups would otherwise reorder the rows)
                       yaxis=dict(tickfont=dict(size=11), categoryorder="array",
                                  categoryarray=comp["candidate"].tolist()))
    st.plotly_chart(fig0, use_container_width=True)
    feats = model_stats["feature_settings"]
    st.caption("Axis starts above zero so the differences are visible. "
               "History = the procedure's past average PACU time as an extra input; "
               f"full = every word that appears in at least {feats['min_df']} cases; "
               f"compressed = {feats['n_svd']} text components.")
    if len(failed):
        st.caption("Not charted (failed to fit, worse than predicting the average): "
                   + "; ".join(f"{c} (CV MAE {m:.1f})"
                               for c, m in zip(failed["candidate"], failed["cv_mae"])))

    table = comparison.rename(columns={
        "candidate": "Candidate", "cv_mae": "CV MAE", "cv_rmse": "CV RMSE", "cv_r2": "CV R²",
        "test_mae": "Test MAE", "test_rmse": "Test RMSE", "test_r2": "Test R²",
        "fit_seconds": "Fit time (s)"})
    with st.expander("Full comparison table"):
        st.dataframe(
            table[["Candidate", "CV MAE", "CV RMSE", "CV R²", "Test MAE", "Test RMSE",
                   "Test R²", "Fit time (s)"]].style.format(precision=2),
            use_container_width=True, hide_index=True)

    st.divider()

    # ── Model vs Benchmark ────────────────────────────────────────────────────
    st.subheader("Model vs. Procedure Median")
    st.caption("Benchmark = median PACU time of past cases of the same procedure "
               "(specialty median when the procedure is rare).")

    comparison2 = pd.DataFrame({
        "Source": ["Model Prediction", "Procedure Median"],
        "RMSE (min)": [model_stats["rmse"], model_stats["bench_rmse"]],
        "MAE (min)": [model_stats["mae"], model_stats["bench_mae"]],
    })
    col_rmse, col_mae = st.columns(2)
    for col, metric in [(col_rmse, "RMSE (min)"), (col_mae, "MAE (min)")]:
        with col:
            fig = px.bar(comparison2, x="Source", y=metric, color="Source",
                         color_discrete_sequence=[_BLUE, _GREY], text_auto=".1f")
            fig.update_layout(showlegend=False, height=320, margin=dict(t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)

    rmse_imp = (1 - model_stats["rmse"] / model_stats["bench_rmse"]) * 100
    mae_imp = (1 - model_stats["mae"] / model_stats["bench_mae"]) * 100
    st.caption(
        f"The model changes RMSE by **{-rmse_imp:+.1f}%** and MAE by **{-mae_imp:+.1f}%** "
        "compared with using the procedure's historical median as the prediction "
        "(negative = smaller error)."
    )

    st.divider()

    # ── Actual vs Predicted ───────────────────────────────────────────────────
    st.subheader("Actual vs. Predicted PACU Time")
    st.info(MADE_UP)

    cal = demo_summary["calibration"]
    fig1 = go.Figure()
    fig1.add_scatter(
        x=cal["pred_mean"], y=cal["actual_q50"], mode="lines+markers", name="Median actual stay",
        line=dict(color=_BLUE, width=2), marker=dict(size=8),
        error_y=dict(type="data", symmetric=False, array=cal["actual_q75"] - cal["actual_q50"],
                     arrayminus=cal["actual_q50"] - cal["actual_q25"], color=_BLUE, thickness=1.2, width=4),
        customdata=np.c_[cal["actual_q25"], cal["actual_q75"]],
        hovertemplate=("Predicted about %{x:.0f} min<br>Actual: median %{y:.0f} min, middle half "
                       "%{customdata[0]:.0f}–%{customdata[1]:.0f} min<extra></extra>"))
    fig1.add_scatter(x=cal["pred_mean"], y=cal["actual_mean"], mode="markers", name="Mean actual stay",
                     marker=dict(symbol="diamond-open", size=9, color=_GREY),
                     hovertemplate="Predicted about %{x:.0f} min<br>Mean actual %{y:.0f} min<extra></extra>")
    lo = float(min(cal["pred_mean"].min(), cal["actual_q25"].min())) * 0.9
    hi = float(max(cal["pred_mean"].max(), cal["actual_q75"].max())) * 1.05
    fig1.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color=_RED, width=2, dash="dash"))
    fig1.add_annotation(x=hi * 0.93, y=hi * 0.86, text="Perfect prediction", showarrow=False,
                        font=dict(color=_RED, size=12))
    fig1.update_layout(height=420, margin=dict(t=20, b=20), xaxis_title="Predicted PACU Time (min)",
                       yaxis_title="Actual PACU Time (min)",
                       legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    st.plotly_chart(fig1, use_container_width=True)
    st.caption(f"The cases in {len(cal)} bands of equal size, by predicted time. Dots: the band's median actual "
               "stay; bars: its middle half (25th–75th percentile). Above the red line, patients stayed "
               "longer than predicted.")

    st.divider()

    # ── Residuals ─────────────────────────────────────────────────────────────
    st.subheader("Residuals Distribution")
    st.caption("Made-up cases, as above.")

    h = demo_summary["residual_hist"]
    fig3 = go.Figure(go.Bar(
        x=(h["left"] + h["right"]) / 2, y=h["share"], width=h["right"] - h["left"],
        marker=dict(color=_BLUE, line=dict(width=0)),
        hovertemplate="%{x:.0f} min: %{y:.1%} of cases<extra></extra>"))
    fig3.add_vline(x=0, line_color=_RED, line_dash="dash", line_width=2,
                   annotation_text="Zero error", annotation_position="top right")
    fig3.update_layout(height=380, margin=dict(t=20, b=20), showlegend=False, bargap=0,
                       xaxis_title="Residual (Predicted − Actual, min)", yaxis=dict(title="Share of cases", tickformat=".0%"))
    st.plotly_chart(fig3, use_container_width=True)

    under = demo_summary["share_under"] * 100
    over = demo_summary["share_over"] * 100
    st.caption(
        f"**{under:.1f}%** of cases are under-predicted (stayed longer than expected) · "
        f"**{over:.1f}%** are over-predicted."
    )

    st.divider()

    # ── Error by specialty ────────────────────────────────────────────────────
    st.subheader("Prediction Error by Specialty")
    st.caption("Made-up cases, as above.")

    by_spec = (demo_summary["by_specialty"]
               .rename(columns={"mae_model": "Model", "mae_benchmark": "Procedure median"})
               [["specialty", "Model", "Procedure median"]]
               .sort_values("Model"))
    long = by_spec.melt(id_vars=["specialty"], value_vars=["Model", "Procedure median"],
                        var_name="Source", value_name="MAE (min)")
    fig4 = px.bar(
        long, x="MAE (min)", y="specialty", color="Source", barmode="group",
        orientation="h", text_auto=".1f",
        color_discrete_map={"Model": _BLUE, "Procedure median": _GREY},
        labels={"specialty": ""},
    )
    fig4.update_layout(height=max(380, len(by_spec) * 46), margin=dict(t=20, b=20),
                       legend_title_text="", yaxis=dict(tickfont=dict(size=11)))
    st.plotly_chart(fig4, use_container_width=True)
    best, worst = by_spec.iloc[0], by_spec.iloc[-1]
    st.caption(
        f"Best: **{best['specialty']}** ({best['Model']:.1f} min MAE) · "
        f"Most challenging: **{worst['specialty']}** ({worst['Model']:.1f} min MAE) · "
        f"specialties with fewer than {demo_summary['min_group']} cases are not shown"
    )

    st.divider()

    # ── Input importance ──────────────────────────────────────────────────────
    st.subheader("What Drives the Prediction")
    fig5 = px.bar(
        importance_df.sort_values("mae_increase"), x="mae_increase", y="input",
        orientation="h", text_auto=".2f", color_discrete_sequence=[_BLUE],
        labels={"mae_increase": "Rise in test MAE when the input is scrambled (min)",
                "input": ""},
    )
    fig5.update_layout(height=320, margin=dict(t=20, b=20))
    st.plotly_chart(fig5, use_container_width=True)
    st.caption("Each input is shuffled across test cases in turn; the bigger the rise in "
               "error, the more the model relies on it.")

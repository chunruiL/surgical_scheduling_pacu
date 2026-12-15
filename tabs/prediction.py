"""
tabs/prediction.py  —  Prediction tab
"""

import streamlit as st


def render(run, case, predict_fn, benchmark_fn, fmt_duration_fn, model_stats):
    description = case["ProcedureDescription"]
    specialty = case["ProcedureSpecialtyDescription"]
    if not run:
        st.info(
            "Fill in the procedure details in the sidebar and click **Predict PACU Time**."
        )

        st.subheader("How far off is it, typically?")
        st.caption("On later cases, none used in training")
        c1, c2 = st.columns(2)
        c1.metric("Model", f"± {model_stats['mae']:.0f} min", help="Mean absolute error.")
        c2.metric("Procedure's usual time", f"± {model_stats['bench_mae']:.0f} min",
                  help="Mean absolute error when every case gets its procedure's median PACU time.")
        return

    if not description.strip():
        st.warning("Please enter a procedure description in the sidebar.")
        return

    with st.spinner("Running prediction …"):
        pred = predict_fn(case)
        bench_min, bench_level = benchmark_fn(specialty, description)

    st.markdown(
        f"""
        <div class="predict-box">
            <p>Predicted Time in PACU</p>
            <h1>{pred:.0f} <span style="font-size:1.8rem">min</span></h1>
            {f'<p style="font-size:1.1rem; margin-top:0.4rem; color:#ccd;">({fmt_duration_fn(pred)})</p>' if pred >= 60 else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    c1, c2 = st.columns(2)
    basis = {
        "procedure": "median of past cases of this procedure",
        "specialty": f"too few past cases of this procedure; median of past {specialty} cases",
        "all cases": "median of all past cases",
    }[bench_level]
    c1.metric("Historical median", f"{bench_min:.0f} min", help=basis)
    c1.caption(basis.capitalize())
    c2.metric("Typical error of the model", f"± {model_stats['mae']:.0f} min",
              help="Mean absolute error on the test period.")
    c2.caption("Mean absolute error on later cases, none used in training")

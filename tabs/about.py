"""
tabs/about.py  —  About tab
"""

import streamlit as st

from pipeline import MIN_PATIENTS


def render(model_stats, comparison, importance_df):
    n_candidates = int((comparison["model"] != "Benchmark").sum())
    top_inputs = importance_df.sort_values("mae_increase", ascending=False)["input"].tolist()
    mae, bench_mae = model_stats["mae"], model_stats["bench_mae"]
    change = (mae / bench_mae - 1) * 100

    st.subheader("About This Project")
    st.markdown(
        f"""
        **PACU Time Predictor** is a machine learning application developed as part of
        the research conducted in Department of Management Sciences at the **University of Waterloo**.
        It adapts the Surgery Duration Predictor to the post-anesthesia care unit (PACU).

        > The model was trained on past scheduled cases from one hospital. What is saved with it is grouped:
        > every stored procedure, label, word and average comes from at least {MIN_PATIENTS} different patients, and no
        > case, patient or surgeon is included. Charts of cases and schedules show the models applied to made-up cases.
        > Not for clinical use.

        ### Problem
        PACU bays and nursing staff are planned around how long each patient will stay
        after surgery. When a stay runs longer than planned, the next patient can be held
        in the operating room; when it runs shorter, a staffed bay sits empty.

        ### Approach
        Past scheduled (non-urgent) cases that went through PACU were used to compare
        **{n_candidates} candidate models**
        (linear regression, random forest, gradient boosting, XGBoost, a neural network and
        averages of the best ones) with {model_stats['cv_folds']}-fold cross-validation.
        The best was **{model_stats['model_name']}**.

        Urgent and emergent cases (surgical priority 1–4) and same-day add-ons are left out:
        they are not on the advance schedule. All inputs are known when the case is scheduled:

        | Input | Details |
        |---|---|
        | Patient type / specialty | One-hot encoded categories |
        | Procedure description | TF-IDF word or character features, optionally compressed to {model_stats['feature_settings']['n_svd']} components |
        | Procedure history | Past average PACU time of the procedure (computed only from training cases) |
        | Booked OR time | Minutes booked for the operation |
        | Scheduled start | Start hour, weekday and planned end time (start + booked time) |
        | Age group / sex / account type | One-hot encoded categories |
        | Previous PACU stays | Number of the patient's earlier PACU stays and the length of the most recent one |

        ### Target
        Minutes from PACU arrival to PACU discharge, **log-transformed** during training.
        Predictions are converted back to minutes.

        ### Key Findings
        - On later cases, not used in training, the model's mean absolute error is **{mae:.1f} min**,
          against **{bench_mae:.1f} min** for the procedure's historical median
          ({change:+.1f}%).
        - PACU time is hard to predict from booking details alone: the model explains
          R² = {model_stats['r2']:.2f} of the variation.
        - The strongest input is the **{top_inputs[0].lower()}**, followed by the
          {top_inputs[1].lower()}.
        """
    )

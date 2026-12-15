"""
app.py  —  PACU Time Predictor
Streamlit entry point: page config, styles, model loading, sidebar, tab wiring.
Tab content lives in tabs/*.py; features and prediction live in pipeline.py.
"""

import datetime as dt
import os
import pickle
import random
from pathlib import Path

import streamlit as st

import pipeline as pl
from tabs import about, model_performance, pacu_planning, prediction, scheduling

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PACU Time Predictor",
    page_icon="🛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styles ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .predict-box {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 14px;
        padding: 2rem;
        text-align: center;
        color: white;
    }
    .predict-box h1 { font-size: 3.5rem; margin: 0.2rem 0; }
    .predict-box p  { color: #aac; margin: 0; }
    /* Suggestion buttons in the sidebar — secondary buttons only */
    section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"] {
        font-size: 0.7rem !important;
        text-align: left !important;
        border: 1px solid rgba(74, 144, 217, 0.35) !important;
        background: rgba(26, 58, 92, 0.55) !important;
        color: white !important;
        padding: 2px 8px !important;
        line-height: 1.3 !important;
    }
    section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"]:hover {
        background: #4A90D9 !important;
        color: white !important;
        border-color: #4A90D9 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Load artifacts ────────────────────────────────────────────────────────────
MODELS_DIR = Path(__file__).resolve().parent / os.environ.get("PACU_MODELS", "models")
ARTIFACTS = ["predictor", "categorical_values", "valid_combinations", "procedure_examples",
             "input_defaults", "model_stats", "model_comparison", "importance_df"]
# The predictor's results on the made-up cases (written by demo/make_demo.py)
SUMMARY = Path(__file__).resolve().parent / "demo" / "results" / "predictor_summary.pkl"


@st.cache_resource(show_spinner="Loading model …")
def load_artifacts() -> dict:
    out = {}
    for name in ARTIFACTS:
        with open(MODELS_DIR / f"{name}.pkl", "rb") as f:
            out[name] = pickle.load(f)
    with open(SUMMARY, "rb") as f:
        out["demo_summary"] = pickle.load(f)
    return out


try:
    art = load_artifacts()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


# ── Helpers ───────────────────────────────────────────────────────────────────

def predict(case: dict) -> float:
    return pl.predict_one(art["predictor"], case)


def benchmark(specialty, description):
    return pl.benchmark_one(art["predictor"]["benchmark"], specialty, description)


def fmt_duration(minutes: float) -> str:
    h, m = int(minutes // 60), int(minutes % 60)
    return f"{h}h {m:02d}m" if h > 0 else f"{m} min"


def default_index(options: list, preferred: str) -> int:
    return options.index(preferred) if preferred in options else 0


# ── Sidebar — inputs ──────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🛏️ PACU Time\nPredictor")
    st.caption("Department of Management Sciences · University of Waterloo")
    st.info("Research demo. Not for clinical use.", icon="🧪")
    st.divider()

    if not model_loaded:
        st.error(
            "**Model not found.**\n\n"
            "Run `python train_and_save.py` first to train and save the model."
        )
        st.stop()

    cat_values = art["categorical_values"]
    valid = art["valid_combinations"]
    rarely_pacu = art["model_stats"]["rarely_pacu"]

    st.subheader("Procedure Details")

    # ── Cascading dropdowns ───────────────────────────────────────────────────
    patient_type = st.selectbox("Patient Type", cat_values["PatientType"])
    if patient_type in rarely_pacu:
        st.warning(f"Most **{patient_type}** cases do not go through PACU. The prediction assumes this one does.")

    valid_specialties = valid["patient_to_specialty"].get(
        patient_type, cat_values["ProcedureSpecialtyDescription"]
    )
    specialty = st.selectbox("Procedure Specialty", valid_specialties)

    # The model covers scheduled (elective) cases only: urgent/emergent cases are not
    # on the advance schedule and were left out of training.
    surgical_priority = 5
    st.caption("Scheduled (elective) cases only: urgent and emergent cases are not "
               "covered by the model.")

    # ── Procedure suggestions ─────────────────────────────────────────────────
    if "shuffle_seed" not in st.session_state:
        st.session_state.shuffle_seed = 0
    if "selected_proc" not in st.session_state:
        st.session_state.selected_proc = ""
    if "prev_specialty_rec" not in st.session_state:
        st.session_state.prev_specialty_rec = ""

    if st.session_state.prev_specialty_rec != specialty:
        st.session_state.shuffle_seed = 0
        st.session_state.selected_proc = ""
        st.session_state.prev_specialty_rec = specialty

    description = st.text_area(
        "Procedure Description",
        value=st.session_state.selected_proc,
        placeholder="Type a description or pick a suggestion below",
        height=90,
    )

    sug_col, btn_col = st.columns([3, 1])
    sug_col.caption("Suggestions")
    if btn_col.button("🔀", help="Shuffle suggestions", use_container_width=True):
        st.session_state.shuffle_seed += 1
        st.session_state.selected_proc = ""
        st.rerun()

    pool = art["procedure_examples"].get(specialty, [])
    rng = random.Random(st.session_state.shuffle_seed)
    shown = rng.sample(pool, min(5, len(pool))) if pool else []

    for proc in shown:
        display = proc if len(proc) <= 42 else proc[:40] + "…"
        display = display[0].upper() + display[1:] if display else display
        if st.button(display, key=f"rec_{proc}", use_container_width=True):
            st.session_state.selected_proc = proc
            st.rerun()

    st.divider()

    # ── Scheduling ────────────────────────────────────────────────────────────
    st.subheader("Scheduling")
    d_col, t_col = st.columns(2)
    sched_date = d_col.date_input("Surgery date", value=dt.date.today())
    sched_time = t_col.time_input("Start time", value=dt.time(8, 0), step=900)

    defaults = art["input_defaults"]
    proc = description.strip().lower()
    booked_default = defaults["booked_by_procedure"].get(proc, defaults["booked_overall"])
    booked = st.number_input(
        "Booked OR time (min)", min_value=5, max_value=900, step=5,
        value=int(round(booked_default / 5) * 5),
        key=f"booked_{proc}",  # resets to the procedure's usual booking when it changes
        help="Pre-filled with the procedure's usual booked time.",
    )

    st.divider()

    # ── Patient ───────────────────────────────────────────────────────────────
    st.subheader("Patient")
    ages = cat_values["AgeGroup"]
    age_group = st.selectbox("Age group", ages,
                             index=default_index(ages, "18-59 Years (Adult)"))
    sexes = cat_values["Sex"]
    sex = st.selectbox("Sex", sexes, index=default_index(sexes, "Female"))
    accounts = cat_values["AccountType"]
    account_type = st.selectbox("Account type", accounts,
                                index=default_index(accounts, "SD"))
    prev_count = st.number_input("Previous PACU stays for this patient", min_value=0,
                                 max_value=50, value=0, step=1)
    prev_minutes = None
    if prev_count > 0:
        prev_minutes = st.number_input("Most recent previous PACU stay (min)",
                                       min_value=1, max_value=1440, value=80, step=5)

    st.divider()
    run = st.button("Predict PACU Time", type="primary", use_container_width=True)

case = {
    "SurgicalPriority": surgical_priority,
    "PatientType": patient_type,
    "ProcedureSpecialtyDescription": specialty,
    "ProcedureDescription": description,
    "BookedMinutes": float(booked),
    "ScheduledDateTime": dt.datetime.combine(sched_date, sched_time),
    "AgeGroup": age_group,
    "Sex": sex,
    "AccountType": account_type,
    "PrevPacuCount": int(prev_count),
    "PrevPacuMinutes": prev_minutes,
}

# ── Main area ─────────────────────────────────────────────────────────────────
tab_predict, tab_model, tab_planning, tab_sched, tab_about = st.tabs(
    ["🔮 Prediction", "📊 ML Analysis", "🛏️ PACU Planning", "🗓️ Scheduling", "ℹ️ About"]
)

with tab_predict:
    prediction.render(
        run, case,
        predict_fn=predict,
        benchmark_fn=benchmark,
        fmt_duration_fn=fmt_duration,
        model_stats=art["model_stats"],
    )

with tab_model:
    model_performance.render(art["model_stats"], art["demo_summary"],
                             art["model_comparison"], art["importance_df"])

with tab_planning:
    pacu_planning.render(art["demo_summary"])

with tab_sched:
    scheduling.render()

with tab_about:
    about.render(art["model_stats"], art["model_comparison"], art["importance_df"])

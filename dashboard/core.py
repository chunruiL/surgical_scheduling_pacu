"""
dashboard/core.py  -  Data for the PACU scheduling dashboard (cached), colours and scenarios.

Everything is read from the evaluation outputs of scheduling/evaluate.py (demo/derived/ and
demo/results/) plus the case table (scheduling.data.load_cases). All cases are made up: see
demo/make_demo.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEMO_TAG = " <span class='demo'>demo · made-up cases</span>"

from scheduling import config as C  # noqa: E402
from scheduling.census import census as _census  # noqa: E402

ROOMS = [f"OR Suite {c}" for c in "ABCDEFG"]
MAIN_TAG = "_service"
OPEN_WEEK = "2030-07-29"                          # a typical week: its change is the closest to the average

# ── Colours ─────────────────────────────────────────────────────────────────────
# Dark theme, in the style of the main app (tabs/): Streamlit dark, blue accent #4A90D9.
# Services: muted mid-tones (OKLCH lightness 0.60-0.82, chroma ~0.1), drawn on the calendar as a soft
# tint with an outline in the colour itself. The eight largest services get a hue each, in a fixed
# order; the rest share a grey. Every block also carries its service code as text.
SERVICE_COLORS = {
    "JOINTS": "#6197cd", "GENERAL": "#d79263", "SPORTS": "#6dbda8", "GYN": "#d08dac",
    "EYE": "#d8c477", "ENT": "#69945f", "URO": "#8972b3", "PLASTICS": "#b96462",
}
OTHER_SERVICE = "#8d9399"
SERVICE_SHORT = {}                                # shorter labels for the bars, if a code is long
BLOCK_TINT, BLOCK_TINT_SELECTED = 0.34, 0.62      # fill opacity of a block, and of the selected block
BG = "#0e1117"                                    # Streamlit's dark background
SERVICE_NAMES = {
    "JOINTS": "Joint replacement", "GENERAL": "General surgery", "SPORTS": "Sports & trauma",
    "GYN": "Gynecology", "EYE": "Eye surgery", "ENT": "Ear, nose & throat", "URO": "Urologic surgery",
    "PLASTICS": "Plastic surgery",
}
# Schedules: the main app's colours (current blue, optimized orange, hindsight green); purples
# lightened a step so they read on the dark background.
POLICY_COLORS = {
    "actual": "#95A5A6", "current": "#4A90D9", "opt_model": "#E67E22", "oracle": "#27AE60",
    "opt_knownuse": "#1ABC9C", "opt_full": "#F5CBA7", "opt_actualdur": "#A569BD",
    "opt_actualpacu": "#D4AC0D", "rule_baseline": "#B07CC6", "rule_model": "#A569BD",
    "opt_baseline": "#F0B27A",
}
BETTER, WORSE = "#27AE60", "#E74C3C"              # fewer / more beds, as in the main app
SURGEON_COLORS = ["#8fb3de", "#e0b07a", "#7cc0a8", "#b9a3e3"]
PACU_COLOR = "#e06c75"
FIXED_COLOR = "#5f6672"


def service_color(s: str) -> str:
    return SERVICE_COLORS.get(s, OTHER_SERVICE)


def service_tint(s: str, alpha: float = BLOCK_TINT) -> str:
    return rgba(service_color(s), alpha)


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {alpha})"


# ── Scenarios (result sets of scheduling/evaluate.py) ──────────────────────────
SCENARIOS = {
    "service": dict(tag="_service", name="Service blocks (main)",
                    about="A block is a run of one service's elective cases in a room-day; the cases "
                          "of any of its surgeons can be put in any order."),
    "surgeon": dict(tag="", name="Surgeon blocks",
                    about="Only each surgeon's own run of consecutive cases can be reordered."),
    "nourgent": dict(tag="_service_nourgent", name="Service blocks, urgent cases removed",
                     about="What-if: urgent cases (priority 0–4) removed from the data entirely."),
    "peakonly": dict(tag="_service_peakonly_cmp", name="Peak + flatness objective only (Mar–May)",
                     labels={"opt_model": "Our model, peak + flatness only",
                             "oracle": "Hindsight, peak + flatness only"},
                     about="Overtime, room-finish and surgeon-clash terms removed from the objective; "
                           "the weekdays of March–May, next to the full objective on the same days."),
    "decomp": dict(tag="_service_decomp_all", name="Which forecast error matters (Mar–May)",
                   about="Our model given the actual OR durations only, or the actual PACU stays "
                         "only; the weekdays of March–May."),
}
LABELS = {
    "actual": "As it happened", "current": "Current practice",
    "rule_baseline": "Rule: longest PACU first (medians)", "rule_model": "Rule: longest PACU first (model)",
    "opt_baseline": "Optimized on procedure medians", "opt_model": "Our model",
    "opt_full": "Our model, full objective", "opt_knownuse": "Our model, PACU use known",
    "opt_actualdur": "Our model + actual OR durations", "opt_actualpacu": "Our model + actual PACU stays",
    "oracle": "Hindsight (perfect forecasts)",
}
POLICY_ORDER = ["actual", "current", "rule_baseline", "rule_model", "opt_baseline", "opt_full",
                "opt_model", "opt_knownuse", "opt_actualdur", "opt_actualpacu", "oracle"]


def files(tag: str) -> dict:
    return {"days": C.DERIVED / f"sched_eval_days_test{tag}.csv",
            "cases": C.DERIVED / f"sched_eval_cases_test{tag}.csv",
            "summary": C.RESULTS / f"evaluation_test{tag}.csv",
            "tod": C.RESULTS / f"tod_profile_test{tag}.csv"}


def available_scenarios() -> list:
    return [k for k, s in SCENARIOS.items() if all(p.exists() for p in files(s["tag"]).values())]


def ready() -> bool:
    return C.DATA_PATH.exists() and "service" in available_scenarios()


# ── Loaders ─────────────────────────────────────────────────────────────────────
TIME_COLS = ["day", "planned_start", "sim_start", "sim_end", "sim_pacu_start", "sim_pacu_end",
             "planned_end", "planned_pacu_start", "planned_pacu_end"]


@st.cache_data(show_spinner="Reading the case data …")
def cases() -> pd.DataFrame:
    """All OR visits (one row per visit) with the fields the dashboard shows."""
    from scheduling.data import load_cases
    c = load_cases()
    keep = ["case_id", "day", "room", "surgeon", "service", "procedure", "priority", "patient_type",
            "movable", "sched", "book_dur", "enter", "exit", "or_min", "pacu_start", "pacu_end",
            "has_pacu", "pacu_min", "period"]
    return c[keep].copy()


@st.cache_data(show_spinner="Reading the scheduling results …")
def results(tag: str = MAIN_TAG) -> pd.DataFrame:
    df = pd.read_csv(files(tag)["cases"])
    for col in TIME_COLS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="ISO8601")
    df["has_pacu"] = df["has_pacu"].astype(bool)
    df["movable"] = df["movable"].astype(bool)
    return df


@st.cache_data
def days_table(tag: str = MAIN_TAG) -> pd.DataFrame:
    return pd.read_csv(files(tag)["days"], parse_dates=["day"])


@st.cache_data
def summary(tag: str = MAIN_TAG) -> pd.DataFrame:
    return pd.read_csv(files(tag)["summary"]).set_index("policy")


@st.cache_data
def tod(tag: str = MAIN_TAG) -> pd.DataFrame:
    """Average patients in PACU by time of day (15-minute steps), one column per policy."""
    t = pd.read_csv(files(tag)["tod"])
    t = t[t["load"] == "all"]
    t["time"] = pd.to_datetime("2000-01-03 " + t["time"])
    return t.pivot(index="time", columns="policy", values="mean")


@st.cache_data(show_spinner="Building the master surgical schedule …")
def blocks() -> pd.DataFrame:
    """One row per service block (a run of one service's elective cases in a room-day) of the
    test period, as the optimizer saw it, with its booked and actual windows and whether our
    model changes its order."""
    res = results(MAIN_TAG)
    cur = res[(res["policy"] == "current") & res["movable"]][["case_id", "day", "room", "block", "seq"]]
    opt = res[(res["policy"] == "opt_model") & res["movable"]].set_index("case_id")
    c = cases().set_index("case_id")
    cur = cur.join(c[["service", "surgeon", "sched", "book_dur", "enter", "exit", "has_pacu"]], on="case_id",
                   rsuffix="_c")
    cur["opt_seq"] = opt["seq"].reindex(cur["case_id"]).to_numpy()
    cur["sched_end"] = cur["sched"] + pd.to_timedelta(cur["book_dur"], unit="min")
    rows = []
    for (day, room, b), g in cur.groupby(["day", "room", "block"]):
        booked = list(g.sort_values("seq")["case_id"])
        model = list(g.sort_values("opt_seq")["case_id"])
        surg = g["surgeon"].drop_duplicates().astype(str).tolist()
        rows.append({
            "block_id": f"{pd.Timestamp(day):%Y-%m-%d}|{room}|{int(b)}", "day": pd.Timestamp(day),
            "room": room, "block": int(b), "service": g["service"].iloc[0],
            "surgeons": ", ".join(surg), "n_surgeons": len(surg), "n_cases": len(g),
            "n_pacu": int(g["has_pacu"].sum()),
            "booked_start": g["sched"].min(), "booked_end": g["sched_end"].max(),
            "actual_start": g["enter"].min(), "actual_end": g["exit"].max(),
            "reordered": booked != model,
        })
    return pd.DataFrame(rows)


@st.cache_data
def fixed_cases() -> pd.DataFrame:
    """Cases that are never re-sequenced (urgent, add-on, off-hours …) in the test period, placed
    on the day they actually used the room."""
    c = cases()
    f = c[~c["movable"] & (c["period"] == "test") & c["enter"].notna() & c["exit"].notna()].copy()
    f["urgent"] = f["priority"].between(0, 4)
    f["day"] = f["enter"].dt.normalize()
    return f[f["room"].isin(ROOMS)]


@st.cache_data
def day_peaks() -> pd.DataFrame:
    d = days_table(MAIN_TAG)
    return d.pivot(index="day", columns="policy", values="peak")


@st.cache_data
def weeks() -> pd.DataFrame:
    """Weeks (Monday) of the test period with the daily PACU peak as it happened and with our model."""
    p = day_peaks().copy()
    p["week"] = p.index - pd.to_timedelta(p.index.dayofweek, unit="D")
    w = p.groupby("week").agg(days=("actual", "size"), actual=("actual", "mean"), opt=("opt_model", "mean"),
                              actual_max=("actual", "max"), opt_max=("opt_model", "max"))
    w["change"] = w["opt"] - w["actual"]
    return w


def parse_block(block_id: str):
    day, room, b = block_id.split("|")
    return pd.Timestamp(day), room, int(b)


@st.cache_data
def block_cases(block_id: str) -> pd.DataFrame:
    """The cases of one block: booked order, what happened, our model's order and its replay."""
    day, room, b = parse_block(block_id)
    res = results(MAIN_TAG)
    cur = res[(res["policy"] == "current") & res["movable"] & (res["day"] == day) & (res["room"] == room)
              & (res["block"] == b)].sort_values("seq")
    ids = cur["case_id"].to_numpy()
    act = res[(res["policy"] == "actual") & res["case_id"].isin(ids)].set_index("case_id").reindex(ids)
    opt = res[(res["policy"] == "opt_model") & res["case_id"].isin(ids)].set_index("case_id").reindex(ids)
    c = cases().set_index("case_id").reindex(ids)
    df = pd.DataFrame({
        "case": [chr(65 + i) for i in range(len(ids))],            # A, B, C … in booked order
        "procedure": c["procedure"].fillna("Unknown procedure").str.capitalize().to_numpy(),
        "surgeon": c["surgeon"].astype(str).to_numpy(),
        "patient_type": c["patient_type"].to_numpy(),
        "booked_start": c["sched"].to_numpy(), "book_min": c["book_dur"].to_numpy(),
        "booked_pos": np.arange(1, len(ids) + 1),
        "act_start": act["sim_start"].to_numpy(), "act_end": act["sim_end"].to_numpy(),
        "act_pacu_start": act["sim_pacu_start"].where(act["has_pacu"]).to_numpy(),
        "act_pacu_end": act["sim_pacu_end"].where(act["has_pacu"]).to_numpy(),
        "opt_start": opt["sim_start"].to_numpy(), "opt_end": opt["sim_end"].to_numpy(),
        "opt_pacu_start": opt["sim_pacu_start"].where(opt["has_pacu"]).to_numpy(),
        "opt_pacu_end": opt["sim_pacu_end"].where(opt["has_pacu"]).to_numpy(),
        "opt_seq": opt["seq"].to_numpy(), "plan_start": opt["planned_start"].to_numpy(),
        "pred_or_min": opt["pred_or_min"].to_numpy(), "p_pacu": opt["p_pacu"].to_numpy(),
        "pred_pacu_min": opt["pred_pacu_min"].to_numpy(),
        "or_min": c["or_min"].to_numpy(), "has_pacu": c["has_pacu"].astype(bool).to_numpy(),
        "pacu_min": c["pacu_min"].where(c["has_pacu"].astype(bool)).to_numpy(),
    }, index=ids)
    df["act_pos"] = df["act_start"].rank(method="first").astype(int)
    df["opt_pos"] = df["opt_seq"].rank(method="first").astype(int)
    return df


def minute_census(starts, ends, day) -> np.ndarray:
    """Patients in PACU in each of the 1,440 minutes of `day` (a stay covers start <= m < end)."""
    d = pd.Timestamp(day)
    return _census(pd.Series(pd.to_datetime(starts)), pd.Series(pd.to_datetime(ends)), d, d + pd.Timedelta(days=1))


@st.cache_data
def day_census(day, policies: tuple, tag: str = MAIN_TAG) -> pd.DataFrame:
    """Minute census of one evaluated day per policy, as the evaluation counts it: that day's
    cases under the policy plus patients still in PACU from earlier days."""
    d = pd.Timestamp(day)
    res, c = results(tag), cases()
    carry = c[c["has_pacu"] & (c["day"] < d) & (c["pacu_end"] > d)]
    out = {}
    for p in policies:
        r = res[(res["policy"] == p) & (res["day"] == d) & res["has_pacu"]]
        out[p] = minute_census(pd.concat([r["sim_pacu_start"], carry["pacu_start"]]),
                               pd.concat([r["sim_pacu_end"], carry["pacu_end"]]), d)
    return pd.DataFrame(out, index=pd.date_range(d, periods=1440, freq="min"))


def beds_95(peaks) -> int:
    return int(np.quantile(np.asarray(peaks), .95, method="inverted_cdf"))


def boot_ci(x, n=4000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), np.nan, np.nan
    m = np.random.default_rng(seed).choice(x, size=(n, len(x))).mean(axis=1)
    return float(x.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))

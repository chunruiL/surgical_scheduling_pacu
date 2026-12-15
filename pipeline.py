"""
pipeline.py  —  Shared features and prediction for the PACU Time Predictor.

Training (train_and_save.py) and the Streamlit app (app.py) both use these
functions, so a case is turned into model inputs the same way everywhere.

Patient protection: a saved predictor holds grouped values only. A procedure, label
or word is stored only if at least MIN_PATIENTS different patients stand behind it;
anything rarer is treated as unknown and gets its specialty's value. Case counts are
not stored, stored minutes are rounded, and surgeons and rooms are not inputs.

A case is one row with the fields in INPUT_COLS (see case_frame). Every field is
known when the case is scheduled.

A fitted predictor is a plain dict saved as models/predictor.pkl:
    {"name": str,
     "members": [{"name": str, "prep": preprocessing state (see fit_transform),
                  "model": fitted regressor that predicts log minutes}, ...],
     "benchmark": see fit_benchmark}
With several members the prediction is the average of their log predictions.
"""

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import (ENGLISH_STOP_WORDS, CountVectorizer,
                                             TfidfVectorizer)
from sklearn.model_selection import KFold

TEXT_COL = "ProcedureDescription"
SPEC_COL = "ProcedureSpecialtyDescription"
PATIENT_COL = "PatientID"      # needed for training only: to count different patients
MIN_PATIENTS = 10              # fewest different patients behind any stored value
CAT_COLS = ["PatientType", SPEC_COL]
NUM_COLS = ["SurgicalPriority"]
# Extra inputs (used when config["extras"] is True)
EXTRA_FIELDS = ["BookedMinutes", "ScheduledDateTime", "AgeGroup", "Sex",
                "AccountType", "PrevPacuCount", "PrevPacuMinutes"]
EXTRA_CAT = ["AgeGroup", "Sex", "AccountType", "Weekday"]
EXTRA_NUM = ["BookedMinutes", "StartHour", "PlannedEndHour", "PrevPacuCount",
             "HasPrevPacu", "PrevPacuLogMin"]
INPUT_COLS = NUM_COLS + CAT_COLS + [TEXT_COL] + EXTRA_FIELDS

CUSTOM_STOP_WORDS = [
    "removal", "extraction", "total", "non", "diagnostic", "performed",
    "procedure", "status", "post", "bilateral", "left", "right", "well",
    "tolerated", "bx", "fx", "tx", "dx", "hx", "sx", "ex",
]


def clean_text(txt) -> str:
    txt = str(txt).lower()
    txt = re.sub(r"[^a-z ]", " ", txt)
    return " ".join(w for w in txt.split() if w not in CUSTOM_STOP_WORDS)


def proc_key(s: pd.Series) -> pd.Series:
    """Key used to look up a procedure's history (case- and space-insensitive)."""
    return s.astype(str).str.strip().str.lower()


def normalize_age_group(s: pd.Series) -> pd.Series:
    """'40 - 59' and '40-59' are the same group."""
    return (s.astype("string").str.strip().str.replace(r"\s*-\s*", "-", regex=True)
            .fillna("Unknown"))


def common(key: pd.Series, patients: pd.Series) -> pd.Index:
    """The values of `key` seen in at least MIN_PATIENTS different patients."""
    n = patients.groupby(key.astype(str).to_numpy()).nunique()
    return n.index[n >= MIN_PATIENTS]


# ── Procedure description → numbers ───────────────────────────────────────────

def _fit_text(texts: pd.Series, patients: pd.Series, kind: str, n_svd: int | None, seed: int,
              min_df: int = 10) -> dict:
    """min_df: a word (or character piece) must appear in at least this many cases, and always in
    at least MIN_PATIENTS different patients."""
    if kind == "word":    # word unigrams + bigrams (the OR-duration model's setup)
        opts = dict(stop_words=list(ENGLISH_STOP_WORDS.union(CUSTOM_STOP_WORDS)), ngram_range=(1, 2))
    elif kind == "char":  # 3-5 character pieces within words: copes with abbreviations
        opts = dict(analyzer="char_wb", ngram_range=(3, 5))
    else:
        raise ValueError(f"unknown text kind: {kind}")
    clean = texts.map(clean_text)
    count = CountVectorizer(min_df=min_df, binary=True, **opts)
    seen = count.fit_transform(clean)
    codes, people = pd.factorize(patients)
    by_patient = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                               shape=(len(people), len(codes))) @ seen
    n_patients = np.asarray((by_patient > 0).sum(axis=0)).ravel()
    terms = count.get_feature_names_out()[n_patients >= MIN_PATIENTS]
    vec = TfidfVectorizer(vocabulary=list(terms), sublinear_tf=True, **opts)
    T = vec.fit_transform(clean)
    svd = TruncatedSVD(n_components=min(n_svd, len(terms) - 1), random_state=seed).fit(T) if n_svd else None
    return {"vectorizer": vec, "svd": svd}


def _text_names(text: dict) -> list[str]:
    if text["svd"] is not None:
        return [f"SVD_{i}" for i in range(text["svd"].n_components)]
    return [f"TFIDF_{t}" for t in text["vectorizer"].get_feature_names_out()]


def _text_block(texts: pd.Series, text: dict):
    T = text["vectorizer"].transform(texts.map(clean_text))
    return T if text["svd"] is None else text["svd"].transform(T)


# ── Smoothed history encoding (average log minutes per procedure) ──────────────

def _fit_history(df: pd.DataFrame, y_log: pd.Series, m: float) -> dict:
    """Average log minutes per procedure, pulled toward its specialty's average (with the weight
    of m cases). Only the smoothed value is kept, rounded, and only for procedures and specialties
    seen in at least MIN_PATIENTS patients; other procedures get the specialty's value."""
    glob = round(float(y_log.mean()), 2)
    who, key = df[PATIENT_COL], proc_key(df[TEXT_COL])
    spec = y_log.groupby(df[SPEC_COL].astype(str)).agg(["mean", "size"])
    spec = spec.loc[spec.index.isin(common(df[SPEC_COL], who))]
    spec_enc = (spec["size"] * spec["mean"] + m * glob) / (spec["size"] + m)
    prior = df[SPEC_COL].astype(str).map(spec_enc).fillna(glob).groupby(key).mean()
    proc = y_log.groupby(key).agg(["mean", "size"])
    enc = (proc["size"] * proc["mean"] + m * prior) / (proc["size"] + m)
    return {"proc_enc": enc[enc.index.isin(common(key, who))].round(2), "spec_enc": spec_enc.round(2),
            "global": glob}


def _history(df: pd.DataFrame, h: dict) -> np.ndarray:
    prior = df[SPEC_COL].astype(str).map(h["spec_enc"]).fillna(h["global"])
    return proc_key(df[TEXT_COL]).map(h["proc_enc"]).fillna(prior).to_numpy(float)


def _out_of_fold(df, y_log, fit, apply, m, seed) -> np.ndarray:
    """Encoding for training rows computed without each row's own target."""
    out = np.empty(len(df))
    for tr, va in KFold(5, shuffle=True, random_state=seed).split(df):
        out[va] = apply(df.iloc[va], fit(df.iloc[tr], y_log.iloc[tr], m))
    return out


# ── Model inputs ──────────────────────────────────────────────────────────────

def _cat_frame(df: pd.DataFrame, extras: bool) -> pd.DataFrame:
    cats = df[CAT_COLS].astype(str)
    if extras:
        ts = pd.to_datetime(df["ScheduledDateTime"])
        cats = cats.assign(
            AgeGroup=normalize_age_group(df["AgeGroup"]).astype(str),
            Sex=df["Sex"].astype("string").fillna("Unknown").astype(str),
            AccountType=df["AccountType"].astype("string").fillna("Unknown").astype(str),
            Weekday=ts.dt.day_name(),
        )
    return cats


def _extra_num(df: pd.DataFrame, prev_fill: float) -> np.ndarray:
    ts = pd.to_datetime(df["ScheduledDateTime"])
    start = (ts.dt.hour + ts.dt.minute / 60).to_numpy(float)
    # Rounded, so the split points a model stores are never one patient's exact value
    booked = (pd.to_numeric(df["BookedMinutes"], errors="coerce") / 5).round().to_numpy(float) * 5
    prev_n = pd.to_numeric(df["PrevPacuCount"], errors="coerce").fillna(0).clip(upper=5).to_numpy(float)
    prev_min = (pd.to_numeric(df["PrevPacuMinutes"], errors="coerce") / 10).round().to_numpy(float) * 10
    has_prev = (prev_n > 0) & ~np.isnan(prev_min)
    prev_log = np.where(has_prev, np.log(np.clip(np.nan_to_num(prev_min, nan=1), 1, None)),
                        prev_fill)
    return np.column_stack([booked, start, start + booked / 60, prev_n,
                            has_prev.astype(float), prev_log])


def _assemble(df: pd.DataFrame, prep: dict, history):
    """Dense DataFrame when the text is compressed (SVD), sparse matrix otherwise.
    Block order must match prep["columns"]."""
    extras = prep["config"].get("extras", False)
    blocks = [df[NUM_COLS].astype(float).to_numpy()]
    if extras:
        blocks.append(_extra_num(df, prep["prev_fill"]))
    blocks.append(pd.get_dummies(_cat_frame(df, extras), dtype=float)
                  .reindex(columns=prep["dummy_cols"], fill_value=0).to_numpy())
    text = _text_block(df[TEXT_COL], prep["text"])
    blocks.append(text)
    if history is not None:
        blocks.append(np.asarray(history, dtype=float).reshape(-1, 1))
    if sp.issparse(text):
        return sp.hstack([b if sp.issparse(b) else sp.csr_matrix(b) for b in blocks],
                         format="csr")
    return pd.DataFrame(np.hstack(blocks), index=df.index, columns=prep["columns"])


def fit_transform(df: pd.DataFrame, y_log: pd.Series, config: dict, seed: int = 42):
    """Fit preprocessing on training cases. Returns (prep, X_train).

    config: {"text": "word" | "char",
             "n_svd": int or None (None = keep every TF-IDF term, sparse),
             "history": bool, "history_m": float,
             "min_df": int (minimum number of cases a text term must appear in),
             "extras": bool (booked OR time, timing, patient fields)}
    df also needs PATIENT_COL, to count the patients behind each label and word.
    The procedure encoding uses out-of-fold values (5 folds) for the training
    rows, so the model never sees a case's own PACU time in its inputs.
    """
    extras = config.get("extras", False)
    text = _fit_text(df[TEXT_COL], df[PATIENT_COL], config["text"], config["n_svd"], seed,
                     config.get("min_df", 10))
    cats = _cat_frame(df, extras)
    dummy_cols = [f"{c}_{v}" for c in cats for v in sorted(common(cats[c], df[PATIENT_COL]))]
    m = config.get("history_m", 10)

    hist_state = hist_train = None
    if config["history"]:
        hist_state = _fit_history(df, y_log, m)
        hist_train = _out_of_fold(df, y_log, _fit_history, _history, m, seed)

    columns = (NUM_COLS + (EXTRA_NUM if extras else []) + dummy_cols + _text_names(text)
               + (["ProcedureHistory"] if config["history"] else []))
    prep = {"config": dict(config), "text": text, "dummy_cols": dummy_cols,
            "history": hist_state, "prev_fill": round(float(y_log.mean()), 2), "columns": columns}
    return prep, _assemble(df, prep, hist_train)


def transform(df: pd.DataFrame, prep: dict):
    """Model inputs for any cases, including a single one. Category levels not
    stored (rare or new) are ignored: all their columns stay 0."""
    hist = _history(df, prep["history"]) if prep["history"] is not None else None
    return _assemble(df, prep, hist)


# ── Benchmark: what a planner would use without the model ─────────────────────

def fit_benchmark(df: pd.DataFrame, minutes: pd.Series) -> dict:
    """Median PACU minutes per procedure, else per specialty, else overall: rounded to 5 minutes,
    for groups of at least MIN_PATIENTS patients."""
    def medians(key):
        med = minutes.groupby(key.to_numpy()).median()
        return (med[med.index.isin(common(key, df[PATIENT_COL]))] / 5).round() * 5
    return {"proc": medians(proc_key(df[TEXT_COL])), "spec": medians(df[SPEC_COL].astype(str)),
            "overall": round(float(minutes.median()) / 5) * 5.0}


def benchmark_minutes(df: pd.DataFrame, bench: dict) -> np.ndarray:
    spec = df[SPEC_COL].astype(str).map(bench["spec"]).fillna(bench["overall"])
    return proc_key(df[TEXT_COL]).map(bench["proc"]).fillna(spec).to_numpy(float)


def benchmark_one(bench: dict, specialty: str, description: str) -> tuple[float, str]:
    """(minutes, 'procedure' | 'specialty' | 'all cases')."""
    key = str(description).strip().lower()
    if key in bench["proc"].index:
        return float(bench["proc"][key]), "procedure"
    if specialty in bench["spec"].index:
        return float(bench["spec"][specialty]), "specialty"
    return bench["overall"], "all cases"


# ── Prediction ────────────────────────────────────────────────────────────────

def predict_log(df: pd.DataFrame, member: dict) -> np.ndarray:
    return np.asarray(member["model"].predict(transform(df, member["prep"])), dtype=float)


def predict_minutes(df: pd.DataFrame, predictor: dict) -> np.ndarray:
    logs = [predict_log(df, m) for m in predictor["members"]]
    return np.exp(np.mean(logs, axis=0))


def case_frame(case: dict) -> pd.DataFrame:
    """One-row frame from a dict of INPUT_COLS fields. Missing extra fields are
    left empty (they only matter for models trained with extras)."""
    row = {c: case.get(c) for c in INPUT_COLS}
    row["ScheduledDateTime"] = pd.to_datetime(row["ScheduledDateTime"])
    return pd.DataFrame([row])


def predict_one(predictor: dict, case: dict) -> float:
    """Predicted PACU minutes for a single case given as a dict of INPUT_COLS."""
    return float(predict_minutes(case_frame(case), predictor)[0])


# ── Results on a set of cases (no case-level rows, no case counts) ────────────
MIN_GROUP = 20      # fewest test cases behind any number shown


def _planned_hours(actual: pd.Series, plan: pd.Series) -> tuple[float, float]:
    """Bay-hours per 100 cases: under-planned (stayed past the plan), over-planned (bay held idle)."""
    diff = actual - plan
    return (float(diff.clip(lower=0).mean() / 60 * 100), float((-diff).clip(lower=0).mean() / 60 * 100))


def summarize_test(actual, predicted, benchmark, specialty, n_bands: int = 20) -> dict:
    """The results the app shows (on made-up cases, see demo/make_demo.py), as shares and averages over at least MIN_GROUP cases:
        share_under, share_over   shares of under-/over-predicted cases
        calibration    bands of equal size by predicted minutes: mean predicted, actual quartiles, mean
        residual_hist  share of cases by predicted - actual minutes: left, right, share
        planning       under-/over-planned bay-hours per 100 cases, per plan ("model", "benchmark")
        by_specialty   MAE and under-/over-planned bay-hours per 100 cases, of model and benchmark
    """
    r = pd.DataFrame({"actual": np.asarray(actual, float), "predicted": np.asarray(predicted, float),
                      "benchmark": np.asarray(benchmark, float), "specialty": np.asarray(specialty, object)})
    res = r["predicted"] - r["actual"]
    n_bands = min(n_bands, len(r) // MIN_GROUP)
    band = pd.qcut(r["predicted"], n_bands, labels=False, duplicates="drop")
    cal = r.groupby(band).agg(pred_mean=("predicted", "mean"), actual_mean=("actual", "mean"),
                              actual_q25=("actual", lambda s: s.quantile(.25)),
                              actual_q50=("actual", "median"),
                              actual_q75=("actual", lambda s: s.quantile(.75))).reset_index(drop=True).round(0)
    edges = np.arange(-150, 151, 10)
    counts, _ = np.histogram(res.clip(edges[0], edges[-1]), bins=edges)
    counts = np.where(counts < MIN_GROUP, 0, counts)
    hist = pd.DataFrame({"left": edges[:-1], "right": edges[1:], "share": (counts / len(r)).round(4)})
    rows = []
    for spec, g in r.groupby("specialty"):
        if len(g) < MIN_GROUP:
            continue
        um, om = _planned_hours(g["actual"], g["predicted"])
        ub, ob = _planned_hours(g["actual"], g["benchmark"])
        rows.append({"specialty": spec, "mae_model": float((g["predicted"] - g["actual"]).abs().mean()),
                     "mae_benchmark": float((g["benchmark"] - g["actual"]).abs().mean()),
                     "under_h_model": um, "over_h_model": om, "under_h_benchmark": ub, "over_h_benchmark": ob})
    return {"share_under": round(float((res < 0).mean()), 3), "share_over": round(float((res > 0).mean()), 3),
            "calibration": cal, "residual_hist": hist,
            "planning": {"model": _planned_hours(r["actual"], r["predicted"]),
                         "benchmark": _planned_hours(r["actual"], r["benchmark"])},
            "by_specialty": pd.DataFrame(rows).round(1), "min_group": MIN_GROUP}

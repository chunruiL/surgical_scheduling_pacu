"""
train_and_save.py  —  Compare models for PACU time and save the best one; fit the scheduling forecasts.

Target: minutes a patient occupies a PACU bay (PacuStartdatetime -> PacuEnddatetime),
for cases that went through PACU. Every input is known when the case is booked.

Steps
  1. Read a case file and keep scheduled (non-urgent) cases with valid PACU times, one row
     per OR visit.
  2. Split by date: cases before the cutoff train and choose the model; later cases are the
     held-out test period.
  3. 5-fold cross-validation on the training period for every candidate (model x input set),
     next to the benchmark (median PACU time of the procedure). Preprocessing is refit
     inside each fold.
  4. Also try averaging the best few candidates.
  5. Refit every candidate on the whole training period and score it on the test period
     (for reporting only: the choice uses cross-validation alone).
  6. Fit the forecaster the scheduling optimizer uses (forecast.py).
  7. Save the best candidate, the forecaster and what the app needs. Only grouped values are saved: nothing
     that fewer than pipeline.MIN_PATIENTS patients stand behind (see pipeline.py).

Run:  python train_and_save.py          made-up cases (demo/synthetic_cases.csv) -> models_demo/
      python train_and_save.py --quick  2 folds, 3 candidates (smoke test)

The app reads models/; to see a model you trained here, start it with
PACU_MODELS=models_demo streamlit run app.py
"""

import argparse
import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from xgboost import XGBRegressor

import forecast as fcst
import pipeline as pl

DATA_PATH = "demo/synthetic_cases.csv"
OUT_DIR = "models_demo"
CUTOFF = "2030-07-01"    # for the made-up cases
MIN_LEAF = 20              # fewest cases in any leaf of a tree model
MAX_MINUTES = 24 * 60  # longer PACU stays are treated as recording errors
SCHEDULED_PRIORITY = 5  # "Scheduled Cases"; 1-4 are urgent/emergent, 0 same-day add-ons
SEED = 42

# ── Settings (found by random search on the training folds) ───────────────────
# n_svd = text components in the "compressed" sets; history_m = cases of "weight" given to the
# specialty average when smoothing; min_df = a text term must appear in at least this many cases.
FEATURE_SETTINGS = {"n_svd": 50, "history_m": 3, "min_df": 10}
PARAMS = {
    "Random Forest": dict(n_estimators=200, max_depth=20, min_samples_leaf=MIN_LEAF, max_features=0.33),
    "Hist. gradient boosting": dict(max_iter=400, learning_rate=0.038, max_leaf_nodes=16,
                                    min_samples_leaf=22, l2_regularization=23.4, max_features=0.41,
                                    loss="absolute_error"),
    "XGBoost": dict(n_estimators=620, learning_rate=0.053, max_depth=3, min_child_weight=30,
                    subsample=0.73, colsample_bytree=0.47, reg_lambda=0.39, reg_alpha=1.6,
                    objective="reg:absoluteerror"),
    "Neural net (MLP)": dict(hidden_layer_sizes=(128, 64), alpha=0.11, learning_rate_init=0.0019,
                             batch_size=128, max_iter=300),
}

NO_EXTRAS = "Words, full + history, original inputs only"


def feature_sets(settings: dict) -> dict:
    """The input sets compared, built from the text and history settings."""
    s = settings
    sets = {
        "Words, compressed": {"text": "word", "n_svd": s["n_svd"], "history": False},
        "Words, compressed + history": {"text": "word", "n_svd": s["n_svd"], "history": True},
        "Characters, compressed + history": {"text": "char", "n_svd": s["n_svd"],
                                             "history": True},
        "Words, full": {"text": "word", "n_svd": None, "history": False},
        "Words, full + history": {"text": "word", "n_svd": None, "history": True},
        # Reference: the best model before the extra inputs were added
        NO_EXTRAS: {"text": "word", "n_svd": None, "history": True, "extras": False},
    }
    for cfg in sets.values():
        cfg.setdefault("extras", True)
        cfg.update(history_m=s["history_m"], min_df=s["min_df"])
    return sets


FEATURE_SETS = feature_sets(FEATURE_SETTINGS)

MODELS = ["Ridge (linear)", "Random Forest", "Hist. gradient boosting", "XGBoost",
          "Neural net (MLP)"]
SPARSE_OK = {"Ridge (linear)", "XGBoost"}  # models run on the full (sparse) word set


def make_model(name: str):
    p = dict(PARAMS.get(name, {}))
    if name == "Ridge (linear)":  # picks its own penalty from the grid (efficient LOO)
        return make_pipeline(MaxAbsScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11)))
    if name == "Random Forest":
        return RandomForestRegressor(**p, n_jobs=-1, random_state=SEED)
    if name == "Hist. gradient boosting":
        return HistGradientBoostingRegressor(**p, early_stopping=False, random_state=SEED)
    if name == "XGBoost":
        return XGBRegressor(**p, tree_method="hist", n_jobs=-1, random_state=SEED)
    if name == "Neural net (MLP)":
        return make_pipeline(StandardScaler(), MLPRegressor(
            **p, early_stopping=True, random_state=SEED))
    raise ValueError(name)


def candidates(quick: bool) -> list[tuple[str, str]]:
    if quick:
        return [("XGBoost", NO_EXTRAS), ("XGBoost", "Words, full + history"),
                ("Random Forest", "Words, compressed + history")]
    out = []
    for fs, cfg in FEATURE_SETS.items():
        if fs == NO_EXTRAS:
            out.append(("XGBoost", fs))
            continue
        for m in MODELS:
            if cfg["n_svd"] is None and m not in SPARSE_OK:
                continue
            out.append((m, fs))
    return out


def label(c) -> str:
    return f"{c[0]} | {c[1]}"


# ── Data ──────────────────────────────────────────────────────────────────────

def read_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    for c in pl.CAT_COLS + [pl.TEXT_COL]:
        df[c] = df[c].astype("string").str.strip()
    return df


def load_visits(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per scheduled OR visit: pl.INPUT_COLS, the patient (used only to count different
    patients), PACU use and minutes, OR minutes, and which of them are valid."""
    t = {c: pd.to_datetime(raw[c], errors="coerce") for c in
         ["ScheduledDateTime", "RoomEnterDateTime", "RoomExitDateTime", "PacuStartdatetime",
          "PacuEnddatetime", "PacuReadyDischargeDateTime"]}
    start, end, ready = t["PacuStartdatetime"], t["PacuEnddatetime"], t["PacuReadyDischargeDateTime"]
    df = raw.copy()
    df["scheduled"] = df["ScheduledDateTime"] = t["ScheduledDateTime"]
    df["SurgicalPriority"] = pd.to_numeric(df["SurgicalPriority"], errors="coerce")
    df["BookedMinutes"] = pd.to_numeric(df["book_dur"], errors="coerce")
    df["AgeGroup"] = pl.normalize_age_group(df["AgeGroup"])
    for c in ["Sex", "AccountType"]:
        df[c] = df[c].astype("string").str.strip().fillna("Unknown")
    df[pl.PATIENT_COL] = df["UnitID"].astype(str)
    df["used_pacu"] = start.notna() & end.notna()
    df["pacu_min"] = (end - start).dt.total_seconds() / 60
    df["or_min"] = (t["RoomExitDateTime"] - t["RoomEnterDateTime"]).dt.total_seconds() / 60
    # A ready-for-discharge time before PACU arrival or after discharge: the stay can't be trusted
    df["pacu_ok"] = df["pacu_min"].between(0, MAX_MINUTES, inclusive="right") & ~((ready < start) | (ready > end))
    df["or_ok"] = df["or_min"].between(0, MAX_MINUTES, inclusive="right")
    # Only cases booked ahead: urgent cases and same-day add-ons are not on the advance schedule
    df = df[df["SurgicalPriority"].eq(SCHEDULED_PRIORITY)].dropna(
        subset=["scheduled", "BookedMinutes", pl.TEXT_COL, *pl.CAT_COLS])
    # One row per OR visit (patient + room entry): a repeated row would count as an earlier stay
    df = df.sort_values("pacu_ok", ascending=False, kind="stable").drop_duplicates(["UnitID", "RoomEnterDateTime"])
    df["has_inputs"] = True

    # The patient's earlier PACU stays
    df = df.sort_values("scheduled", kind="stable")
    who = df[pl.PATIENT_COL]
    df["PrevPacuCount"] = df["pacu_ok"].astype(int).groupby(who).cumsum() - df["pacu_ok"]
    last = df["pacu_min"].where(df["pacu_ok"]).groupby(who).ffill()
    df["PrevPacuMinutes"] = last.groupby(who).shift(1)
    return df[["scheduled", pl.PATIENT_COL, "used_pacu", "pacu_min", "pacu_ok", "or_min", "or_ok", "has_inputs",
               *pl.INPUT_COLS]].sort_index().reset_index(drop=True)


# ── Evaluation ────────────────────────────────────────────────────────────────

def score(y, p) -> dict:
    return {"mae": mean_absolute_error(y, p),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "r2": r2_score(y, p)}


def cross_validate(train: pd.DataFrame, cands, n_folds: int):
    """Out-of-fold log predictions for every candidate, plus the benchmark."""
    y_log = np.log(train["pacu_min"])
    oof = {c: np.full(len(train), np.nan) for c in cands}
    bench = np.full(len(train), np.nan)
    secs = {c: 0.0 for c in cands}
    folds = KFold(n_folds, shuffle=True, random_state=SEED).split(train)
    for k, (tr, va) in enumerate(folds, 1):
        d_tr, d_va = train.iloc[tr], train.iloc[va]
        bench[va] = pl.benchmark_minutes(d_va, pl.fit_benchmark(d_tr, d_tr["pacu_min"]))
        for fs in dict.fromkeys(c[1] for c in cands):
            prep, X_tr = pl.fit_transform(d_tr, y_log.iloc[tr], FEATURE_SETS[fs], SEED)
            X_va = pl.transform(d_va, prep)
            for c in [c for c in cands if c[1] == fs]:
                t = time.time()
                model = make_model(c[0]).fit(X_tr, y_log.iloc[tr])
                oof[c][va] = model.predict(X_va)
                secs[c] += time.time() - t
                mae = mean_absolute_error(d_va["pacu_min"], np.exp(oof[c][va]))
                print(f"  fold {k}/{n_folds} | {label(c):70s} MAE {mae:6.2f} "
                      f"({time.time() - t:5.1f}s)", flush=True)
    return oof, bench, {c: s / n_folds for c, s in secs.items()}


def fit_all(train: pd.DataFrame, cands) -> dict:
    """Fit every candidate on the whole training period -> {candidate: member}."""
    y_log = np.log(train["pacu_min"])
    members = {}
    for fs in dict.fromkeys(c[1] for c in cands):
        prep, X = pl.fit_transform(train, y_log, FEATURE_SETS[fs], SEED)
        for c in [c for c in cands if c[1] == fs]:
            members[c] = {"name": label(c), "prep": prep,
                          "model": make_model(c[0]).fit(X, y_log)}
            print(f"  fitted {label(c)}", flush=True)
    return members


IMPORTANCE_GROUPS = {
    "Procedure description": ["ProcedureDescription"],
    "Patient type": ["PatientType"],
    "Specialty": ["ProcedureSpecialtyDescription"],
    "Booked OR time": ["BookedMinutes"],
    "Scheduled start (hour, weekday)": ["ScheduledDateTime"],
    "Age group": ["AgeGroup"],
    "Sex": ["Sex"],
    "Account type": ["AccountType"],
    "Previous PACU stays": ["PrevPacuCount", "PrevPacuMinutes"],
}


def input_importance(predictor: dict, df: pd.DataFrame, repeats: int = 3) -> pd.DataFrame:
    """How much the test MAE rises when one input is shuffled across cases."""
    rng = np.random.default_rng(SEED)
    base = mean_absolute_error(df["pacu_min"], pl.predict_minutes(df, predictor))
    rows = []
    for nice, cols in IMPORTANCE_GROUPS.items():
        rises = []
        for _ in range(repeats):
            shuffled = df.copy()
            order = rng.permutation(len(df))
            for col in cols:  # shuffle grouped columns together
                shuffled[col] = df[col].to_numpy()[order]
            rises.append(mean_absolute_error(df["pacu_min"],
                                             pl.predict_minutes(shuffled, predictor)) - base)
        rows.append({"input": nice, "mae_increase": float(np.mean(rises))})
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False)


# ── Main ──────────────────────────────────────────────────────────────────────

def run(raw: pd.DataFrame, out_dir: str, cutoff: str = CUTOFF, quick: bool = False):
    """Compare the candidates on the cases in `raw` and save the best to out_dir.
    Returns (predictor, training cases, test cases)."""
    warnings.filterwarnings("ignore", category=UserWarning)
    t0 = time.time()
    visits = load_visits(raw)
    df = visits[visits["pacu_ok"]]
    train = df[df["scheduled"] < cutoff].reset_index(drop=True)
    test = df[df["scheduled"] >= cutoff].reset_index(drop=True)
    print(f"Training period: {len(train):,} cases (before {cutoff}) | test period: "
          f"{len(test):,} cases ({test['scheduled'].min():%Y-%m-%d} to "
          f"{test['scheduled'].max():%Y-%m-%d})")

    cands = candidates(quick)
    n_folds = 2 if quick else 5
    print(f"\nCross-validating {len(cands)} candidates, {n_folds} folds", flush=True)
    oof, bench_oof, secs = cross_validate(train, cands, n_folds)

    # Averages of the best candidates (one per model type, extra inputs only)
    ranked = sorted([c for c in cands if c[1] != NO_EXTRAS],
                    key=lambda c: mean_absolute_error(train["pacu_min"], np.exp(oof[c])))
    best_per_model = {}
    for c in ranked:
        best_per_model.setdefault(c[0], c)
    tops = list(best_per_model.values())  # best input set of each model, best first
    ensembles = {f"Average of top {k}": tops[:k] for k in (2, 3) if len(tops) >= k}

    print("\nFitting every candidate on the whole training period", flush=True)
    members = fit_all(train, cands)
    bench = pl.fit_benchmark(train, train["pacu_min"])
    test_log = {c: pl.predict_log(test, members[c]) for c in cands}

    rows = [{"candidate": "Benchmark: procedure median", "model": "Benchmark",
             "inputs": "Past cases of the same procedure",
             **{f"cv_{k}": v for k, v in score(train["pacu_min"], bench_oof).items()},
             **{f"test_{k}": v for k, v in
                score(test["pacu_min"], pl.benchmark_minutes(test, bench)).items()},
             "fit_seconds": 0.0}]
    for c in cands:
        rows.append({"candidate": label(c), "model": c[0], "inputs": c[1],
                     **{f"cv_{k}": v for k, v in
                        score(train["pacu_min"], np.exp(oof[c])).items()},
                     **{f"test_{k}": v for k, v in
                        score(test["pacu_min"], np.exp(test_log[c])).items()},
                     "fit_seconds": secs[c]})
    for name, group in ensembles.items():
        cv_pred = np.exp(np.mean([oof[c] for c in group], axis=0))
        te_pred = np.exp(np.mean([test_log[c] for c in group], axis=0))
        rows.append({"candidate": f"{name}: " + " + ".join(c[0] for c in group),
                     "model": name, "inputs": "; ".join(label(c) for c in group),
                     **{f"cv_{k}": v for k, v in score(train["pacu_min"], cv_pred).items()},
                     **{f"test_{k}": v for k, v in score(test["pacu_min"], te_pred).items()},
                     "fit_seconds": sum(secs[c] for c in group)})
    comparison = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)

    with pd.option_context("display.width", 220, "display.max_colwidth", 80):
        print("\nAll candidates, sorted by cross-validated MAE (minutes):")
        print(comparison.drop(columns=["model", "inputs"])
              .to_string(float_format="{:.3f}".format))

    # Choose by cross-validation only, among candidates that use every input
    eligible = comparison[(comparison["model"] != "Benchmark")
                          & (comparison["inputs"] != NO_EXTRAS)]
    best = eligible.iloc[0]
    if best["model"].startswith("Average of top"):
        group = ensembles[best["model"]]
    else:
        group = [(best["model"], best["inputs"])]
    predictor = {"name": best["candidate"], "members": [members[c] for c in group],
                 "benchmark": bench}
    pred = pl.predict_minutes(test, predictor)
    bench_test = pl.benchmark_minutes(test, bench)
    print(f"\nChosen: {predictor['name']}")

    # ── Forecasts for the scheduling optimizer ───────────────────────────────
    before, later = visits[visits["scheduled"] < cutoff], visits[visits["scheduled"] >= cutoff].reset_index(drop=True)
    forecaster, _ = fcst.fit_forecaster(before)
    f, ok, orok = fcst.forecast(later, forecaster), later["pacu_ok"], later["or_ok"]
    print("\nForecaster on the test period: "
          f"PACU use AUC {roc_auc_score(later['used_pacu'], f['p_pacu']):.3f} | PACU stay MAE "
          f"{mean_absolute_error(later.loc[ok, 'pacu_min'], f.loc[ok, 'pacu_q50']):.1f} min, below q50/q80/q90: "
          + "/".join(f"{(later.loc[ok, 'pacu_min'] <= f.loc[ok, c]).mean():.0%}" for c in ["pacu_q50", "pacu_q80", "pacu_q90"])
          + f" | OR MAE {mean_absolute_error(later.loc[orok, 'or_min'], f.loc[orok, 'or_q50']):.1f} min "
          f"(booked time {mean_absolute_error(later.loc[orok, 'or_min'], later.loc[orok, 'BookedMinutes']):.1f})")

    # ── Artifacts for the app ────────────────────────────────────────────────
    os.makedirs(out_dir, exist_ok=True)
    who = train[pl.PATIENT_COL]
    has_pacu = raw["PacuStartdatetime"].notna() & raw["PacuEnddatetime"].notna()
    pacu_share = has_pacu.groupby(raw["PatientType"]).mean()
    stats = {
        "target": "Minutes in PACU (PacuEnddatetime - PacuStartdatetime)",
        "model_name": predictor["name"],
        **score(test["pacu_min"], pred),
        **{f"bench_{k}": v for k, v in score(test["pacu_min"], bench_test).items()},
        "cv_mae": float(best["cv_mae"]), "cv_folds": n_folds,
        "rarely_pacu": sorted(t for t in pl.common(train["PatientType"], who) if pacu_share[t] < 0.5),
        "feature_settings": FEATURE_SETTINGS,
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }

    # What the app's menus offer: only values seen in at least pl.MIN_PATIENTS patients
    key = pl.proc_key(train[pl.TEXT_COL])
    known = train[key.isin(pl.common(key, who))]
    examples = {spec: [str(d) for d in g.str.strip().str.lower().value_counts().index[:15]]
                for spec, g in known.groupby(pl.SPEC_COL)[pl.TEXT_COL]}
    cats = {c: sorted(pl.common(train[c], who)) for c in [*pl.CAT_COLS, "AgeGroup", "Sex", "AccountType"]}

    def combos(cols):
        n = train.groupby(cols)[pl.PATIENT_COL].nunique()
        return [k for k in n.index[n >= pl.MIN_PATIENTS] if all(v in cats[c] for v, c in zip(k, cols))]

    to_spec = {}
    for pt, spec in combos(["PatientType", pl.SPEC_COL]):
        to_spec.setdefault(pt, []).append(spec)
    valid = {"patient_to_specialty": to_spec}
    booked = known.groupby(key[known.index])["BookedMinutes"].median()
    input_defaults = {"booked_by_procedure": ((booked / 5).round() * 5).to_dict(),
                      "booked_overall": round(train["BookedMinutes"].median() / 5) * 5.0}
    artifacts = {
        "predictor.pkl": predictor,
        "forecaster.pkl": forecaster,
        "categorical_values.pkl": cats,
        "valid_combinations.pkl": valid,
        "procedure_examples.pkl": examples,
        "input_defaults.pkl": input_defaults,
        "model_stats.pkl": stats,
        "model_comparison.pkl": comparison,
        "importance_df.pkl": input_importance(predictor, test),
    }
    for fname, obj in artifacts.items():
        with open(f"{out_dir}/{fname}", "wb") as f:
            pickle.dump(obj, f)
    print(f"Saved {len(artifacts)} files to {out_dir}/")
    print("\nInput importance (rise in test MAE when shuffled, minutes):")
    print(artifacts["importance_df.pkl"].to_string(index=False, float_format="{:.2f}".format))

    # ── Checks ───────────────────────────────────────────────────────────────
    with open(f"{out_dir}/predictor.pkl", "rb") as f:
        loaded = pickle.load(f)
    assert np.allclose(pl.predict_minutes(test, loaded), pred), "reload mismatch"
    sample = test.head(25)
    single = [pl.predict_one(loaded, row) for row in sample[pl.INPUT_COLS].to_dict("records")]
    assert np.allclose(single, pl.predict_minutes(sample, loaded)), "single != batch"
    print("Checks passed: reloaded model matches; one-at-a-time = batch predictions.")
    print(f"Total time: {(time.time() - t0) / 60:.1f} min")
    return predictor, train, test


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="2 folds, 3 candidates")
    ap.add_argument("--data", default=DATA_PATH, help="case file (default: the made-up cases)")
    ap.add_argument("--cutoff", default=CUTOFF, help="first day of the test period")
    ap.add_argument("--out", default=OUT_DIR, help="output folder")
    args = ap.parse_args()
    run(read_raw(args.data), args.out, args.cutoff, args.quick)


if __name__ == "__main__":
    main()

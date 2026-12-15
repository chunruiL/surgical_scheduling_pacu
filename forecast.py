"""
forecast.py  —  Forecasts the scheduling optimizer needs, for cases known only by their booking.

    p_pacu                          chance the case goes to the PACU
    pacu_q50, pacu_q80, pacu_q90    PACU minutes if it does (median, 80th and 90th percentile)
    pacu_mean                       expected PACU minutes if it does
    or_q50, or_mean                 OR minutes (median, mean)

One XGBoost model per output, on the features of pipeline.py, with the same patient protection: see
pipeline.MIN_PATIENTS. A fitted forecaster is a plain dict, saved as models/forecaster.pkl by
train_and_save.py and applied to the made-up cases by demo/make_demo.py.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from xgboost import XGBClassifier, XGBRegressor

import pipeline as pl

FEATURES = {"text": "word", "n_svd": None, "history": True, "history_m": 3, "min_df": 10, "extras": True}
# min_child_weight: at least 30 cases per leaf (regressions count each case as 1); for the
# classifier a case weighs at most 0.25, so 6 means at least 24 cases
PARAMS = dict(n_estimators=400, learning_rate=0.05, max_depth=4, min_child_weight=30, subsample=0.8,
              colsample_bytree=0.6, reg_lambda=1.0, tree_method="hist", n_jobs=-1, random_state=42)
# rows used, value whose procedure average is an input, {output: (target, model)}
GROUPS = {
    "use": ("has_inputs", "used_pacu", {"p_pacu": ("used_pacu", "clf")}),
    "stay": ("pacu_ok", "log_pacu", {"pacu_q50": ("log_pacu", .5), "pacu_q80": ("log_pacu", .8),
                                     "pacu_q90": ("log_pacu", .9), "pacu_mean": ("pacu_min", "mean")}),
    "or": ("or_ok", "log_or", {"or_q50": ("log_or", .5), "or_mean": ("or_min", "mean")}),
}


def _model(kind):
    if kind == "clf":
        return XGBClassifier(**{**PARAMS, "min_child_weight": 6}, objective="binary:logistic")
    if kind == "mean":
        return XGBRegressor(**PARAMS, objective="reg:squarederror")
    return XGBRegressor(**PARAMS, objective="reg:quantileerror", quantile_alpha=kind)


def _fit(cases: pd.DataFrame) -> dict:
    out = {}
    for name, (rows, hist, outputs) in GROUPS.items():
        d = cases[cases[rows]]
        prep, X = pl.fit_transform(d, d[hist].astype(float), FEATURES)
        out[name] = {"prep": prep, "models": {o: _model(kind).fit(X, d[t].astype(float))
                                              for o, (t, kind) in outputs.items()}}
    return out


def _raw(cases: pd.DataFrame, groups: dict) -> pd.DataFrame:
    out = {}
    for name, g in groups.items():
        X = pl.transform(cases, g["prep"])
        for o, m in g["models"].items():
            if o == "p_pacu":
                out[o] = m.predict_proba(X)[:, 1]
            else:
                p = m.predict(X)
                out[o] = np.exp(p) if GROUPS[name][2][o][0].startswith("log") else np.clip(p, 1, None)
    return pd.DataFrame(out, index=cases.index).astype(float)


def fit_forecaster(visits: pd.DataFrame, n_folds: int = 5, seed: int = 42):
    """Fit on one row per scheduled OR visit (train_and_save.load_visits). The two upper PACU
    quantiles are then scaled so that they cover 80% and 90% of the out-of-fold stays.
    Returns (forecaster, out-of-fold forecasts)."""
    v = visits.reset_index(drop=True)
    v["log_pacu"] = np.log(v["pacu_min"].where(v["pacu_ok"]))
    v["log_or"] = np.log(v["or_min"].where(v["or_ok"]))
    oof = pd.concat([_raw(v.iloc[va], _fit(v.iloc[tr]))
                     for tr, va in KFold(n_folds, shuffle=True, random_state=seed).split(v)]).sort_index()
    ok = v["pacu_ok"]
    scale = {c: round(float(np.quantile(v.loc[ok, "pacu_min"] / oof.loc[ok, c], q)), 3)
             for c, q in [("pacu_q80", .8), ("pacu_q90", .9)]}
    fc = {"groups": _fit(v), "scale": scale}
    return fc, _finish(oof, scale)


def _finish(f: pd.DataFrame, scale: dict) -> pd.DataFrame:
    f = f.copy()
    for c, k in scale.items():
        f[c] = f[c] * k
    f["pacu_q80"] = f[["pacu_q50", "pacu_q80"]].max(axis=1)
    f["pacu_q90"] = f[["pacu_q80", "pacu_q90"]].max(axis=1)
    return f


def forecast(cases: pd.DataFrame, forecaster: dict) -> pd.DataFrame:
    """Forecasts for any cases with the columns in pipeline.INPUT_COLS."""
    return _finish(_raw(cases, forecaster["groups"]), forecaster["scale"])

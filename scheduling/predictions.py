"""
scheduling/predictions.py  -  Prediction files: baseline builder, loader with fallbacks, oracle.

File contract (one row per raw CSV row, joined on row_id):
    row_id, EncounterID, split ("train"/"test"/"other"), oof,
    p_pacu, pacu_q50, pacu_q80, pacu_q90, pacu_mean   (PACU minutes given PACU use),
    or_q50, or_mean                                   (OR room minutes)
NaN = no prediction -> fall back (model file -> baseline -> book_dur for OR minutes).

Baseline (training-period scheduled cases only: SurgicalPriority 5, scheduled before
config.CUTOFF; predictions for other rows use the same tables and are never used to plan):
    p_pacu   share of the procedure's training cases with PACU start and end times
             (procedure with >= 5 cases, else specialty, else patient type, else overall)
    pacu_*   quantiles / mean of the procedure's training PACU minutes (>= 5 stays, else
             specialty, else overall); stays in (0, 1440] min with a consistent ready time
    or_*     book_dur
`oof` follows the model file: True only for training rows predicted out-of-fold. Baseline
training rows are in-sample, so the baseline's `oof` is False everywhere.
On loading, `pacu_mean` is floored at `pacu_q50` per case.

    python -m scheduling.predictions                 # write the baseline file
    python -m scheduling.predictions --check PATH    # check a prediction file is complete
"""

import argparse

import numpy as np
import pandas as pd

from . import config as C
from .data import load_cases, period_of, read_raw


def _key(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def build_baseline(raw: pd.DataFrame | None = None, cases: pd.DataFrame | None = None) -> pd.DataFrame:
    raw = read_raw() if raw is None else raw
    cases = load_cases() if cases is None else cases
    # Scheduled cases only (priority 5): the optimiser re-sequences only those
    tr = cases[(cases["period"] == "train") & cases["priority"].eq(5)].copy()   # one row per OR visit
    tr["proc"] = _key(tr["procedure"])
    tr["used"] = tr["has_pacu_times"].astype(float)

    def share(col):
        g = tr.groupby(col)["used"].agg(["mean", "size"])
        return g.loc[g["size"] >= C.MIN_GROUP, "mean"]

    stays = tr[tr["has_pacu"] & ~tr["ready_out_of_order"]]

    def dist(col):
        g = stays.groupby(col)["pacu_min"]
        d = pd.DataFrame({"pacu_q50": g.quantile(.5), "pacu_q80": g.quantile(.8),
                          "pacu_q90": g.quantile(.9), "pacu_mean": g.mean(), "n": g.size()})
        return d[d["n"] >= C.MIN_GROUP].drop(columns="n")

    out = pd.DataFrame({"row_id": raw["row_id"], "EncounterID": raw["EncounterID"]})
    day = pd.to_datetime(raw["ScheduledDate"], errors="coerce")
    out["split"] = period_of(day).to_numpy()
    out["oof"] = False
    proc, spec, ptype = _key(raw["ProcedureDescription"]), raw["ProcedureSpecialtyDescription"].astype(str), raw["PatientType"].astype(str)

    p = proc.map(share("proc"))
    p = p.fillna(spec.map(share("specialty"))).fillna(ptype.map(share("patient_type")))
    out["p_pacu"] = p.fillna(tr["used"].mean()).to_numpy()

    dp, ds = dist("proc"), dist("specialty")
    overall = {"pacu_q50": stays["pacu_min"].quantile(.5), "pacu_q80": stays["pacu_min"].quantile(.8),
               "pacu_q90": stays["pacu_min"].quantile(.9), "pacu_mean": stays["pacu_min"].mean()}
    for c in ["pacu_q50", "pacu_q80", "pacu_q90", "pacu_mean"]:
        v = proc.map(dp[c]).fillna(spec.map(ds[c])).fillna(overall[c])
        out[c] = v.round(1).to_numpy()
    bd = pd.to_numeric(raw["book_dur"], errors="coerce")
    out["or_q50"] = bd.to_numpy()
    out["or_mean"] = bd.to_numpy()
    return out


def write_baseline(path=C.BASELINE_PREDICTIONS) -> pd.DataFrame:
    b = build_baseline()
    b.to_csv(path, index=False)
    return b


def check_predictions(path) -> dict:
    """Does the file exist, have every column and one row per raw row?"""
    from pathlib import Path
    path = Path(path)
    if not path.exists():
        return {"exists": False, "complete": False}
    df = pd.read_csv(path)
    n_raw = int(load_cases()["n_rows"].sum())
    missing = [c for c in ["row_id", *C.PRED_COLS] if c not in df.columns]
    ids_ok = (not missing) and df["row_id"].nunique() == n_raw and set(df["row_id"]) == set(range(n_raw))
    return {"exists": True, "rows": int(len(df)), "expected_rows": n_raw, "missing_columns": missing,
            "complete": bool(ids_ok and len(df) == n_raw),
            "nan_share": {c: round(float(df[c].isna().mean()), 4) for c in C.PRED_COLS if c in df.columns}}


def load_predictions(path, cases: pd.DataFrame | None = None, baseline: pd.DataFrame | None = None) -> pd.DataFrame:
    """Visit-level predictions indexed by case_id, NaNs filled from the baseline then book_dur.

    The visit takes the predictions of its first raw row (copies of a visit share inputs)."""
    cases = load_cases() if cases is None else cases
    df = pd.read_csv(path)
    missing = [c for c in ["row_id", *C.PRED_COLS] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks columns {missing}")
    df = df.drop_duplicates("row_id").set_index("row_id")
    pr = df.reindex(cases["row_id"].to_numpy())[C.PRED_COLS].copy()
    pr.index = cases["case_id"].to_numpy()
    pr.index.name = "case_id"
    pr["n_filled"] = pr.isna().sum(axis=1)
    if "gap" in df.columns:   # optional planned OR exit -> PACU arrival minutes (else params plan_gap)
        pr["gap"] = df["gap"].reindex(cases["row_id"].to_numpy()).to_numpy()
    if pr[C.PRED_COLS].isna().any().any():
        if baseline is None:
            baseline = (pd.read_csv(C.BASELINE_PREDICTIONS) if C.BASELINE_PREDICTIONS.exists()
                        else build_baseline(cases=cases))
        b = baseline.drop_duplicates("row_id").set_index("row_id").reindex(cases["row_id"].to_numpy())[C.PRED_COLS]
        b.index = pr.index
        pr[C.PRED_COLS] = pr[C.PRED_COLS].fillna(b)
    bd = pd.Series(cases["book_dur"].to_numpy(), index=pr.index)
    for c in ["or_q50", "or_mean"]:
        pr[c] = pr[c].fillna(bd)
    pr["p_pacu"] = pr["p_pacu"].clip(0, 1)
    pr["pacu_mean"] = pr[["pacu_mean", "pacu_q50"]].max(axis=1)
    for c in C.PRED_COLS[1:]:
        pr[c] = pr[c].clip(lower=1)
    return pr


def oracle_predictions(cases: pd.DataFrame) -> pd.DataFrame:
    """'Predictions' equal to what actually happened (PACU use, PACU minutes, OR minutes)."""
    pr = pd.DataFrame(index=pd.Index(cases["case_id"].to_numpy(), name="case_id"))
    pr["p_pacu"] = cases["has_pacu"].astype(float).to_numpy()
    pm = cases["pacu_min"].where(cases["has_pacu"]).fillna(1).to_numpy()
    for c in ["pacu_q50", "pacu_q80", "pacu_q90", "pacu_mean"]:
        pr[c] = pm
    om = cases["or_min"].where(cases["or_valid"]).fillna(cases["book_dur"]).to_numpy()
    pr["or_q50"] = om
    pr["or_mean"] = om
    pr["gap"] = cases["gap_pacu"].clip(0, 60).fillna(2).to_numpy()
    pr["n_filled"] = 0
    return pr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(C.BASELINE_PREDICTIONS), help="where to write the baseline")
    ap.add_argument("--check", default=None, help="check a prediction file instead of building")
    a = ap.parse_args()
    if a.check:
        print(check_predictions(a.check))
        return
    b = build_baseline()
    b.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(b):,} rows")
    print(b.groupby("split")[C.PRED_COLS].mean().round(2).to_string())


if __name__ == "__main__":
    main()

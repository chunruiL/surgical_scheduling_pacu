"""
scheduling/evaluate.py  -  Build schedules from predictions, replay them with actual durations,
and compare policies on the realised PACU census.

Policies
    actual          what happened (observed timestamps)
    current         the booked/actual order replayed in the simulator (fair reference)
    rule_<label>    each surgeon block ordered longest expected PACU first (p_pacu x q50)
    opt_<label>     CP-SAT re-sequencing with the predictions in --predictions
    oracle          CP-SAT re-sequencing with the actual OR minutes, PACU use and PACU minutes

Examples
    python -m scheduling.evaluate --predictions demo/derived/pacu_predictions_baseline.csv --label baseline
    python -m scheduling.evaluate --predictions demo/derived/pacu_predictions.csv --label model --policies rule,opt
    python -m scheduling.evaluate --summary-only
Per-case and per-day results are merged into demo/derived/sched_eval_{cases,days,solve}_<period>.csv
(rows of the same policy and day are replaced); the summary goes to
demo/results/evaluation_<period>.{md,csv}.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .census import census, day_metrics, peak_summary

CAPS = (8, 10)
_G = {}


def _load_cases():
    """data.load_cases(), without urgent (priority 0-4) cases when config.drop_urgent()."""
    from .data import load_cases
    c = load_cases()
    if C.drop_urgent():
        c = c[~c["priority"].between(0, 4)].copy()
    return c


# ---------------------------------------------------------------------------------------------
def _init(pred_path, label, params, policies):
    from .data import load_cases, planned_turnover
    from .optimize import background_profile
    from .predictions import load_predictions, oracle_predictions
    cases = _load_cases()
    _G.update(cases=cases, turnover=planned_turnover(cases), label=label, policies=policies,
              params={**C.DEFAULT_PARAMS, **params},
              bg=background_profile(cases, int({**C.DEFAULT_PARAMS, **params}["slot"])),
              preds=load_predictions(pred_path, cases) if pred_path else None,
              oracle=oracle_predictions(cases))


def _run_day(day):
    from .optimize import optimize_day
    from .schedule import current_schedule, rule_schedule
    from .simulate import actual_result, simulate_day
    g = _G
    cases, P, turn, lab = g["cases"], g["params"], g["turnover"], g["label"]
    dc = cases[cases["day"] == day]
    out, solves = [], []
    keep = ["case_id", "block", "planned_end", "planned_pacu_start", "planned_pacu_end",
            "pred_or_min", "p_pacu", "pred_pacu_min"]

    def add(sched, name):
        sim = simulate_day(sched, dc, P, turn)
        sim["policy"] = name
        sim = sim.merge(sched[keep], on="case_id", how="left")
        out.append(sim)

    for pol in g["policies"]:
        t = time.time()
        if pol == "actual":
            out.append(actual_result(dc, "actual"))
        elif pol == "current":
            add(current_schedule(day, cases, g["preds"], P), "current")
        elif pol == "rule":
            add(rule_schedule(dc, g["preds"], P, turn, policy=f"rule_{lab}"), f"rule_{lab}")
        elif pol == "opt":
            s = optimize_day(dc, g["preds"], P, g["bg"], turn, policy=f"opt_{lab}")
            add(s, f"opt_{lab}")
            solves.append({"day": day, "policy": f"opt_{lab}", **s.attrs["solve"]})
        elif pol == "oracle":
            po = {**P, "pacu_quantile": "pacu_q50"}
            s = optimize_day(dc, g["oracle"], po, g["bg"], turn, policy="oracle")
            add(s, "oracle")
            solves.append({"day": day, "policy": "oracle", **s.attrs["solve"]})
    return pd.concat(out, ignore_index=True), solves


# ---------------------------------------------------------------------------------------------
def policy_census(cases: pd.DataFrame, res: pd.DataFrame, policy: str, t0, t1):
    """Continuous minute census under `policy`: (all patients, scheduled/movable cases only).
    Movable cases of the evaluated days take their simulated stays; every other case (urgent,
    add-on, off-hours, other days) keeps its actual stay as a fixed background load."""
    r = res[(res["policy"] == policy) & res["movable"]]
    replaced = set(r["case_id"])
    rs = r[r["has_pacu"].astype(bool)]
    mv = cases[cases["has_pacu"] & cases["movable"] & ~cases["case_id"].isin(replaced)]
    sched = census(pd.concat([mv["pacu_start"], rs["sim_pacu_start"]], ignore_index=True),
                   pd.concat([mv["pacu_end"], rs["sim_pacu_end"]], ignore_index=True), t0, t1)
    bg = cases[cases["has_pacu"] & ~cases["movable"]]
    return sched + census(bg["pacu_start"], bg["pacu_end"], t0, t1), sched


def day_table(cases: pd.DataFrame, res: pd.DataFrame, days) -> pd.DataFrame:
    """Per day and policy: total census metrics, the scheduled cases' own census (`*_sched`)
    and the fixed background (`*_bg`, identical across policies)."""
    from .simulate import or_metrics
    days = sorted(pd.to_datetime(pd.Series(days)).unique())
    t0 = pd.Timestamp(days[0]) - pd.Timedelta(days=1)
    t1 = pd.Timestamp(days[-1]) + pd.Timedelta(days=2)
    rows = []
    for pol in res["policy"].unique():
        cen, sch = policy_census(cases, res, pol, t0, t1)
        bgc = cen - sch
        rp = res[res["policy"] == pol]
        by_day = dict(tuple(rp.groupby("day")))
        for d in days:
            i = int((pd.Timestamp(d) - t0) / pd.Timedelta(minutes=1))
            c, cs, cb = cen[i:i + 1440], sch[i:i + 1440], bgc[i:i + 1440]
            m = day_metrics(c, caps=CAPS)
            ms = day_metrics(cs, caps=())
            m.update({"peak_sched": ms["peak"], "var_sched": ms["var_7_21"], "bed_hours_sched": ms["bed_hours"],
                      "peak_bg": int(cb.max()), "bed_hours_bg": float(cb.sum() / 60),
                      "bg_at_peak": int(cb[int(np.argmax(c))]), "bg_mean_7_17": float(cb[420:1020].mean())})
            m.update(or_metrics(by_day[d]) if d in by_day else {})
            rows.append({"day": d, "policy": pol, **m})
    return pd.DataFrame(rows)


def _merge_save(new: pd.DataFrame, path, keys=("policy", "day")):
    if path.exists():
        old = pd.read_csv(path, parse_dates=["day"])
        k = new[list(keys)].drop_duplicates()
        old = old.merge(k.assign(_x=1), on=list(keys), how="left")
        old = old[old["_x"].isna()].drop(columns="_x")
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


# ---------------------------------------------------------------------------------------------
def _boot_ci(x: np.ndarray, fn=np.mean, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    v = np.array([fn(x[i]) for i in idx])
    return float(np.quantile(v, .025)), float(np.quantile(v, .975))


def summarize(period="test", ref="current") -> pd.DataFrame:
    """Policy comparison over the days every policy was evaluated on."""
    days_path = C.DERIVED / f"sched_eval_days_{period}{C.out_tag()}.csv"
    d = pd.read_csv(days_path, parse_dates=["day"])
    pols = list(d["policy"].unique())
    order = [p for p in ["actual", "current"] if p in pols] + sorted(p for p in pols if p.startswith("rule_")) \
        + sorted(p for p in pols if p.startswith("opt_")) + [p for p in ["oracle"] if p in pols]
    order += [p for p in pols if p not in order]
    common = d.groupby("day")["policy"].nunique()
    common = common[common == len(pols)].index
    d = d[d["day"].isin(common)]
    wide = {m: d.pivot(index="day", columns="policy", values=m) for m in
            ["peak", "var_7_21", "bed_hours", f"min_above_{CAPS[0]}", f"min_above_{CAPS[1]}",
             f"bedmin_above_{CAPS[0]}", "overtime_min", "finish_mean_h", "conflict_min", "peak_time_h",
             "peak_sched", "var_sched", "bed_hours_sched", "peak_bg", "bed_hours_bg", "bg_at_peak"]}
    rows = []
    for p in order:
        pk = wide["peak"][p]
        ps = peak_summary(pk)
        r = {"policy": p, "days": ps["days"], "peak_mean": ps["mean"], "peak_sd": ps["std"],
             "peak_p95": ps["p95"], "peak_max": ps["max"], "beds_95pct_days": ps["beds_95pct_days"],
             "beds_100pct_days": ps["beds_100pct_days"],
             "var_7_21_mean": wide["var_7_21"][p].mean(), "bed_hours_mean": wide["bed_hours"][p].mean(),
             f"min_above_{CAPS[0]}_mean": wide[f"min_above_{CAPS[0]}"][p].mean(),
             f"min_above_{CAPS[1]}_mean": wide[f"min_above_{CAPS[1]}"][p].mean(),
             f"bedmin_above_{CAPS[0]}_mean": wide[f"bedmin_above_{CAPS[0]}"][p].mean(),
             "overtime_min_mean": wide["overtime_min"][p].mean(),
             "finish_mean_h": wide["finish_mean_h"][p].mean(),
             "conflict_min_mean": wide["conflict_min"][p].mean()}
        pss = peak_summary(wide["peak_sched"][p])
        r.update({"sched_peak_mean": pss["mean"], "sched_peak_sd": pss["std"], "sched_peak_p95": pss["p95"],
                  "sched_peak_max": pss["max"], "sched_beds_95pct_days": pss["beds_95pct_days"],
                  "sched_var_mean": wide["var_sched"][p].mean(),
                  "sched_bed_hours_mean": wide["bed_hours_sched"][p].mean(),
                  "bg_bed_hours_mean": wide["bed_hours_bg"][p].mean(),
                  "bg_peak_mean": wide["peak_bg"][p].mean(),
                  "bg_at_peak_mean": wide["bg_at_peak"][p].mean(),
                  "peak_minus_sched_peak_mean": (pk - wide["peak_sched"][p]).mean()})
        if ref in pols and p != ref:
            diff = (pk - wide["peak"][ref]).to_numpy(dtype=float)
            r["d_peak_mean"] = diff.mean()
            r["d_peak_ci_lo"], r["d_peak_ci_hi"] = _boot_ci(diff)
            r["days_lower"] = float((diff < 0).mean())
            r["days_higher"] = float((diff > 0).mean())
            r["wilcoxon_p"] = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
            a, b = pk.to_numpy(dtype=float), wide["peak"][ref].to_numpy(dtype=float)
            r["d_p95_ci_lo"], r["d_p95_ci_hi"] = _boot_ci(np.c_[a, b], lambda z: np.quantile(z[:, 0], .95) - np.quantile(z[:, 1], .95))
            dv = (wide["var_7_21"][p] - wide["var_7_21"][ref]).to_numpy(dtype=float)
            r["d_var_mean"] = dv.mean()
            r["d_var_ci_lo"], r["d_var_ci_hi"] = _boot_ci(dv)
            do = (wide["overtime_min"][p] - wide["overtime_min"][ref]).to_numpy(dtype=float)
            r["d_overtime_mean"] = do.mean()
            dsch = (wide["peak_sched"][p] - wide["peak_sched"][ref]).to_numpy(dtype=float)
            r["d_sched_peak_mean"] = dsch.mean()
            r["d_sched_peak_ci_lo"], r["d_sched_peak_ci_hi"] = _boot_ci(dsch)
            r["sched_days_lower"] = float((dsch < 0).mean())
            r["sched_days_higher"] = float((dsch > 0).mean())
        rows.append(r)
    tab = pd.DataFrame(rows)
    C.RESULTS.mkdir(exist_ok=True, parents=True)
    tab.to_csv(C.RESULTS / f"evaluation_{period}{C.out_tag()}.csv", index=False)
    # aggregate tables for charts: share of days by peak beds, mean census by time of day
    dist = (d.groupby("policy")["peak"].value_counts(normalize=True).rename("share_of_days")
            .reset_index().rename(columns={"peak": "peak_beds"}).sort_values(["policy", "peak_beds"]))
    dist.to_csv(C.RESULTS / f"peak_distribution_{period}{C.out_tag()}.csv", index=False)
    try:
        tod_profiles(period, common).to_csv(C.RESULTS / f"tod_profile_{period}{C.out_tag()}.csv", index=False)
    except FileNotFoundError:
        pass
    _write_md(tab, period, len(common), ref)
    return tab


def tod_profiles(period: str, days, step: int = 15) -> pd.DataFrame:
    """Mean (and p90) census by time of day per policy over `days` (aggregate, for charts)."""
    from .data import load_cases
    cases = _load_cases()
    res = pd.read_csv(C.DERIVED / f"sched_eval_cases_{period}{C.out_tag()}.csv")
    for c in ["day", "sim_pacu_start", "sim_pacu_end"]:
        res[c] = pd.to_datetime(res[c], format="ISO8601")
    days = sorted(pd.to_datetime(pd.Series(days)).unique())
    t0, t1 = pd.Timestamp(days[0]) - pd.Timedelta(days=1), pd.Timestamp(days[-1]) + pd.Timedelta(days=2)
    idx = np.array([int((pd.Timestamp(x) - t0) / pd.Timedelta(minutes=1)) for x in days])
    out = []
    for pol in res["policy"].unique():
        cen, sch = policy_census(cases, res, pol, t0, t1)
        for name, arr in [("all", cen), ("scheduled_only", sch)]:
            M = np.stack([arr[i:i + 1440] for i in idx])
            for k in range(0, 1440, step):
                blk = M[:, k:k + step]
                out.append({"policy": pol, "load": name, "time": f"{k // 60:02d}:{k % 60:02d}",
                            "mean": float(blk.mean()), "p90_of_max": float(np.quantile(blk.max(axis=1), .9))})
    return pd.DataFrame(out)


def _write_md(t: pd.DataFrame, period, ndays, ref):
    f = lambda v, k=2: "" if pd.isna(v) else f"{v:.{k}f}"
    L = [f"# Policy comparison, {period} period ({ndays} weekdays with electives)", "",
         "Realised PACU census after replaying each schedule with actual durations. "
         + ("A bed is occupied from PACU arrival until the patient is ready for discharge (discharge delay left out). "
            if C.pacu_time() == "recovery" else "")
         + ("Urgent cases (priority 0-4) are removed from the data entirely (no room, surgeon or PACU use). "
            if C.drop_urgent() else "")
         + 
         f"Differences are paired by day against `{ref}` (current order replayed in the same simulator).", "",
         "| policy | mean peak | sd | p95 | max | beds 95% days | beds 100% | within-day var | bed-h/day | "
         f"min > {CAPS[0]} | min > {CAPS[1]} | overtime min/day | mean room finish |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        fh = r["finish_mean_h"]
        L.append(f"| {r['policy']} | {f(r['peak_mean'])} | {f(r['peak_sd'])} | {f(r['peak_p95'], 1)} | {f(r['peak_max'], 0)} | "
                 f"{r['beds_95pct_days']} | {r['beds_100pct_days']} | {f(r['var_7_21_mean'])} | {f(r['bed_hours_mean'], 1)} | "
                 f"{f(r[f'min_above_{CAPS[0]}_mean'], 0)} | {f(r[f'min_above_{CAPS[1]}_mean'], 1)} | {f(r['overtime_min_mean'], 0)} | "
                 f"{int(fh):02d}:{int(round((fh % 1) * 60)):02d} |")
    if "d_peak_mean" in t.columns:
        L += ["", f"Paired differences vs `{ref}` (95% bootstrap CI over days):", "",
              "| policy | d mean peak | CI | days lower / higher | Wilcoxon p | d p95 peak CI | d within-day var | CI | d overtime min/day |",
              "|---|---|---|---|---|---|---|---|---|"]
        for _, r in t.dropna(subset=["d_peak_mean"]).iterrows():
            L.append(f"| {r['policy']} | {r['d_peak_mean']:+.3f} | [{r['d_peak_ci_lo']:+.2f}, {r['d_peak_ci_hi']:+.2f}] | "
                     f"{r['days_lower']:.0%} / {r['days_higher']:.0%} | {r['wilcoxon_p']:.3g} | "
                     f"[{r['d_p95_ci_lo']:+.1f}, {r['d_p95_ci_hi']:+.1f}] | {r['d_var_mean']:+.3f} | "
                     f"[{r['d_var_ci_lo']:+.2f}, {r['d_var_ci_hi']:+.2f}] | {r['d_overtime_mean']:+.1f} |")
    L += ["", "Scheduled (re-sequenced) cases' own PACU census, without the fixed background:", "",
          "| policy | mean peak | sd | p95 | max | beds 95% days | within-day var | d mean peak vs ref | CI | days lower / higher |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        dd = "" if pd.isna(r.get("d_sched_peak_mean")) else f"{r['d_sched_peak_mean']:+.3f}"
        ci = "" if pd.isna(r.get("d_sched_peak_mean")) else f"[{r['d_sched_peak_ci_lo']:+.2f}, {r['d_sched_peak_ci_hi']:+.2f}]"
        lh = "" if pd.isna(r.get("d_sched_peak_mean")) else f"{r['sched_days_lower']:.0%} / {r['sched_days_higher']:.0%}"
        L.append(f"| {r['policy']} | {f(r['sched_peak_mean'])} | {f(r['sched_peak_sd'])} | {f(r['sched_peak_p95'], 1)} | "
                 f"{f(r['sched_peak_max'], 0)} | {r['sched_beds_95pct_days']} | {f(r['sched_var_mean'])} | {dd} | {ci} | {lh} |")
    r0 = t.iloc[0]
    L += ["", f"Fixed background (non-scheduled cases + patients carried over from the night before; identical in every policy): "
          f"{r0['bg_bed_hours_mean']:.1f} bed-hours per day vs {r0['sched_bed_hours_mean']:.1f} for the scheduled cases; "
          f"daily background peak {r0['bg_peak_mean']:.2f} beds on average; background patients present at the moment of the "
          f"daily peak {r0['bg_at_peak_mean']:.2f}; total peak minus scheduled-only peak {r0['peak_minus_sched_peak_mean']:.2f} beds."]
    (C.RESULTS / f"evaluation_{period}{C.out_tag()}.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------
def evaluate(predictions, label, policies, period="test", days=None, sample=None, params=None,
             jobs=4, seed=0, verbose=True):
    from .data import load_cases
    params = params or {}
    cases = _load_cases()
    if days is None:
        days = sorted(cases.loc[cases["movable"] & (cases["period"] == period), "day"].unique())
        if sample:
            rng = np.random.default_rng(seed)
            days = sorted(rng.choice(days, size=min(sample, len(days)), replace=False))
    days = [pd.Timestamp(x) for x in days]
    t = time.time()
    res, solves = [], []
    if jobs > 1:
        with ProcessPoolExecutor(jobs, initializer=_init, initargs=(predictions, label, params, policies)) as ex:
            futs = {ex.submit(_run_day, d): d for d in days}
            for k, fu in enumerate(as_completed(futs)):
                r, s = fu.result()
                res.append(r)
                solves += s
                if verbose and (k + 1) % 10 == 0:
                    print(f"  {k + 1}/{len(days)} days, {time.time() - t:.0f}s", flush=True)
    else:
        _init(predictions, label, params, policies)
        for k, d in enumerate(days):
            r, s = _run_day(d)
            res.append(r)
            solves += s
            if verbose and (k + 1) % 10 == 0:
                print(f"  {k + 1}/{len(days)} days, {time.time() - t:.0f}s", flush=True)
    res = pd.concat(res, ignore_index=True)
    dt = day_table(cases, res, days)
    _merge_save(res, C.DERIVED / f"sched_eval_cases_{period}{C.out_tag()}.csv")
    _merge_save(dt, C.DERIVED / f"sched_eval_days_{period}{C.out_tag()}.csv")
    if solves:
        _merge_save(pd.DataFrame(solves), C.DERIVED / f"sched_eval_solve_{period}{C.out_tag()}.csv")
    if verbose:
        print(f"done: {len(days)} days x {res['policy'].nunique()} policies in {time.time() - t:.0f}s")
    return res, dt, pd.DataFrame(solves)


def _parse_params(kv):
    out = {}
    for s in kv or []:
        k, v = s.split("=", 1)
        if k not in C.DEFAULT_PARAMS:
            raise SystemExit(f"unknown parameter {k}; choose from {list(C.DEFAULT_PARAMS)}")
        d = C.DEFAULT_PARAMS[k]
        out[k] = (v.lower() in ("1", "true", "yes")) if isinstance(d, bool) else type(d)(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default=str(C.BASELINE_PREDICTIONS), help="prediction CSV (contract schema)")
    ap.add_argument("--label", default=None, help="policy suffix; default 'model' for pacu_predictions.csv, "
                    "'baseline' for the baseline file, else the file stem")
    ap.add_argument("--policies", default="actual,current,rule,opt,oracle")
    ap.add_argument("--period", default="test", choices=["test", "train"])
    ap.add_argument("--days", default=None, help="comma-separated dates (default: every weekday with electives)")
    ap.add_argument("--sample", type=int, default=None, help="random sample of N days")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=5, help="days solved in parallel")
    ap.add_argument("--time-limit", type=float, default=None, help="CP-SAT seconds per day")
    ap.add_argument("--workers", type=int, default=None, help="CP-SAT threads per day")
    ap.add_argument("--param", action="append", help="override a parameter, e.g. --param pacu_quantile=survival")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--pacu-time", choices=["stay", "recovery"], default=None,
                    help="stay (default): a bed is used PacuStart -> PacuEnd; recovery: PacuStart -> "
                         "PacuReadyDischarge (discharge delay left out). Outputs get the suffix _recovery")
    ap.add_argument("--drop-urgent", action="store_true",
                    help="remove urgent cases (priority 0-4) from the data entirely (what-if); use with --tag")
    ap.add_argument("--tag", default=None, help="output file suffix (default '' for stay, '_recovery' for recovery)")
    a = ap.parse_args()
    if a.pacu_time:
        os.environ["PACU_TIME"] = a.pacu_time      # read by config.pacu_time, inherited by workers
    if a.tag is not None:
        os.environ["SCHED_TAG"] = a.tag
    if a.drop_urgent:
        os.environ["SCHED_DROP_URGENT"] = "1"      # read by config.drop_urgent, inherited by workers
    print(f"PACU time: {C.pacu_time()} | urgent cases dropped: {C.drop_urgent()} | output suffix: '{C.out_tag()}'")
    if not a.summary_only:
        from pathlib import Path
        stem = Path(a.predictions).stem
        label = a.label or {"pacu_predictions": "model", "pacu_predictions_baseline": "baseline"}.get(stem, stem)
        params = _parse_params(a.param)
        if a.time_limit is not None:
            params["time_limit"] = a.time_limit
        if a.workers is not None:
            params["workers"] = a.workers
        elif a.jobs > 1:
            params.setdefault("workers", max(1, (os.cpu_count() or 4) // a.jobs))
        days = a.days.split(",") if a.days else None
        print(f"predictions={a.predictions} label={label} params={json.dumps(params)}")
        evaluate(a.predictions, label, a.policies.split(","), a.period, days, a.sample, params, a.jobs, a.seed)
    tab = summarize(a.period)
    print((C.RESULTS / f"evaluation_{a.period}{C.out_tag()}.md").read_text())


if __name__ == "__main__":
    main()

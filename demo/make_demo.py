"""
demo/make_demo.py  -  Applies the trained models to a made-up operating-room department.

1. Book     invents a department (7 rooms, a weekly room schedule drawn at random, surgeons, urgent
            add-ons) and books made-up patients into it. Only the procedure names and their usual
            booked times come from the models' files. It is set in 2030 so it cannot be mistaken for
            a real one.
2. Forecast models/forecaster.pkl predicts each case's OR time, chance of PACU and PACU stay.
3. Happen   what "actually" happens to each case is drawn at random around its forecast, with invented
            differences between procedures and surgeons that the models do not know about.
4. Optimize the scheduling evaluation (optimizer + replay) runs on these cases, for five result sets:
            service blocks (main) · surgeon blocks · service blocks with urgent cases removed ·
            peak + flatness objective only (March-May) · which forecast error matters (March-May)

    python demo/make_demo.py               # everything; about 25 minutes
    python demo/make_demo.py --cases-only  # steps 1-3 (seconds)

Because outcomes are drawn around the forecasts, the demo shows how the method works, not how accurate the
models are or what a real hospital would gain.

Writes (all made up):
    demo/synthetic_cases.csv       the cases
    demo/derived/                  forecasts and per-case / per-day evaluation results
    demo/results/                  summary tables (evaluation, time-of-day profile, and
                                   predictor_summary.pkl: the PACU time predictor on the test days)
"""

import argparse
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RNG = np.random.default_rng(2030)

# service -> procedures the models know, with an invented mix (weight)
PROCS = {
    "JOINTS": [("knee total replacement", 5), ("hip total replacement non cemented", 4), ("shoulder total", 1),
               ("shoulder reverse arthroplasty", 1), ("knee total revision", 1)],
    "GENERAL": [("laparoscopy cholecystectomy", 5), ("hernia inguinal repair w/wo mesh", 4),
                ("hernia umbilical repair w/wo mesh", 2), ("thyroidectomy", 1),
                ("laparoscopy hemicolectomy right", 1), ("breast lumpectomy with sentinal node", 3)],
    "SPORTS": [("knee arthroscopy", 4), ("shoulder arthroscopy rotator cuff repair", 3), ("knee arthroscopy acl repair", 3),
               ("mtp toe fusion", 2), ("elbow ulnar nerve transposition", 1)],
    "GYN": [("myosure hysteroscopy", 4), ("laparoscopy hysterectomy total", 3), ("laparoscopy salpingectomy", 3),
            ("novasure ablation", 2), ("laparoscopy ovarian cystectomy", 2)],
    "EYE": [("cataract extraction w/iol implant", 1)],
    "ENT": [("tonsillectomy", 3), ("ear tympanostomy/myringotomy w/tubes", 3), ("functional endoscopic sinus surgery", 2),
            ("septorhinoplasty", 1), ("adenoidectomy", 2)],
    "URO": [("cysto ureteroscopy", 3), ("transurethral resection prostate turp", 2), ("hydrocelectomy", 1),
            ("transurethral resection bladder tumor turbt", 3), ("cysto lithotripsy w/wo laser", 2)],
    "PLASTICS": [("breast reduction mammoplasty", 3), ("face lesion excision", 3), ("breast mound revision", 2),
                 ("breast reconstruction with implants", 1)],
}
URGENT = [("GENERAL", "laparoscopy appendectomy"), ("URO", "cysto insertion stent(s)"),
          ("GENERAL", "laparoscopy cholecystectomy"), ("ENT", "tonsillectomy")]
SPECIALTY = {"JOINTS": "Orthopedic", "GENERAL": "General", "SPORTS": "Orthopedic", "GYN": "Gynecological Obstetrics",
             "EYE": "Ophthalmology", "ENT": "Ears, Nose and Throat", "URO": "Urology", "PLASTICS": "Plastics"}
N_SURGEONS = {"JOINTS": 4, "GENERAL": 5, "SPORTS": 4, "GYN": 3, "EYE": 2, "ENT": 2, "URO": 3, "PLASTICS": 2}
# labels as the models know them
DAY, ADMIT, JOINT_DAY, CHILD = ("Same Day Surgery (SD)(Out Pt in OR)", "A.M. Admission (AC)", "SDJ-AMA",
                                "Pediatric SDS (in OR)")
ADULT_AGES = ["18-59 Years (Adult)", "60-79 Years (Adult)", "80+ Years (Adult)"]
P_ADMIT = {"JOINTS": .5, "GENERAL": .2, "GYN": .2, "URO": .15}                     # share admitted after surgery

# Weekly master surgical schedule, drawn at random from a list of service shares:
# room -> Mon..Fri; a day is one service or (service, window) parts
FULL, AM, PM = ("08:00", "15:30"), ("08:00", "11:45"), ("12:15", "15:30")
MSS = {
    "OR Suite A": ["GYN", "GENERAL", [("ENT", AM), ("JOINTS", PM)], "SPORTS", [("GYN", AM), ("JOINTS", PM)]],
    "OR Suite B": ["JOINTS", "GENERAL", "GENERAL", "GENERAL", "EYE"],
    "OR Suite C": ["PLASTICS", "SPORTS", "JOINTS", "URO", "JOINTS"],
    "OR Suite D": ["SPORTS", "EYE", "PLASTICS", "EYE", [("ENT", AM), ("EYE", PM)]],
    "OR Suite E": ["GYN", "GENERAL", "GYN", "URO", "GENERAL"],
    "OR Suite F": ["URO", [("GENERAL", AM), ("JOINTS", PM)], "SPORTS", "ENT", [("GENERAL", AM), ("JOINTS", PM)]],
    "OR Suite G": ["JOINTS", "URO", "SPORTS", "JOINTS", "JOINTS"],
}
TRAIN_DAYS = pd.bdate_range("2030-01-07", "2030-02-22")      # before config.CUTOFF: sets the planned turnovers
TEST_DAYS = pd.bdate_range("2030-03-04", "2030-08-30")       # the six months the dashboards show
HOLIDAYS = {pd.Timestamp(d) for d in                         # no elective lists
            ["2030-04-19", "2030-05-20", "2030-07-01", "2030-08-05"]}
SUBSET_END = "2030-05-31"      # the peak + flatness and forecast-error sets use March-May only


def _t(day, hhmm):
    return day + pd.Timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[3:]))


def _segments(room, wd):
    plan = MSS[room][wd]
    return [(plan, FULL)] if isinstance(plan, str) else plan


def book_cases(days, usual_booked: dict) -> pd.DataFrame:
    """The booked lists: which case is in which room on which day, in which order, and who the patient is."""
    pool = RNG.choice(np.arange(1001, 1100), size=sum(N_SURGEONS.values()), replace=False)
    surgeons, k = {}, 0
    for s, n in N_SURGEONS.items():
        surgeons[s], k = list(pool[k:k + n]), k + n
    rows = []
    for day in days:
        free = {s: list(RNG.permutation(v)) for s, v in surgeons.items()}
        if day not in HOLIDAYS:
            for room in MSS:
                if RNG.random() < .05:                             # room not staffed today
                    continue
                for svc, (a, b) in _segments(room, day.dayofweek):
                    start, end = _t(day, a), _t(day, b)
                    # one surgeon, or (30% of full days) two of the same service taking halves
                    n_s = 2 if (b == FULL[1] and a == FULL[0] and RNG.random() < .3 and len(free[svc]) >= 2) else 1
                    who = [(free[svc].pop() if free[svc] else RNG.choice(surgeons[svc])) for _ in range(n_s)]
                    procs, w = [p for p, _ in PROCS[svc]], np.array([p[1] for p in PROCS[svc]], float)
                    booked, used = [], 0
                    while True:
                        p = procs[RNG.choice(len(procs), p=w / w.sum())]
                        need = usual_booked[p] + (20 if booked else 0)
                        if booked and used + need > (end - start).total_seconds() / 60 + 10:
                            break
                        booked.append(p)
                        used += need
                    booked = [p for p in booked if RNG.random() > .04] or booked[:1]     # cancellations
                    if RNG.random() < .5:                          # many surgeons book long cases first
                        booked.sort(key=lambda p: -usual_booked[p])
                    sched = start
                    for i, p in enumerate(booked):
                        surgeon = who[min(i * n_s // len(booked), n_s - 1)]
                        rows.append(_booking(day, room, svc, surgeon, p, 5, sched, usual_booked[p]))
                        sched = sched + pd.Timedelta(minutes=usual_booked[p] + 20)
        for _ in range(RNG.poisson(1.0)):                          # urgent cases and same-day add-ons
            svc, p = URGENT[RNG.choice(len(URGENT))]
            room = RNG.choice(["OR Suite B", "OR Suite E", "Add On"], p=[.35, .35, .3])
            sched = (_t(day, "09:00") + pd.Timedelta(minutes=float(RNG.uniform(0, 540)))).floor("min")
            prio = int(RNG.choice([1, 2, 3, 4], p=[.15, .3, .3, .25]))
            rows.append(_booking(day, room, svc, RNG.choice(surgeons[svc]), p, prio, sched, usual_booked[p]))
    df = pd.DataFrame(rows)
    df.insert(0, "EncounterID", RNG.choice(np.arange(10**7, 10**8), size=len(df), replace=False))
    df.insert(1, "UnitID", RNG.choice(np.arange(10**6, 10**7), size=len(df), replace=False))
    return df


def _booking(day, room, svc, surgeon, proc, prio, sched, booked):
    if svc == "ENT" and RNG.random() < .6:
        kind, age, account = CHILD, RNG.choice(["0-7 Years (Paediatric)", "8-17 Years (Paediatric)"]), "PD"
    else:
        admit = RNG.random() < P_ADMIT.get(svc, 0)
        kind = ADMIT if admit else (JOINT_DAY if svc == "JOINTS" else DAY)
        older = svc in ("JOINTS", "EYE", "URO")
        age, account = RNG.choice(ADULT_AGES, p=[.3, .55, .15] if older else [.68, .27, .05]), "AC" if admit else "SD"
    female = svc == "GYN" or "breast" in proc
    sex = "Female" if female else "Male" if "prostate" in proc or "hydrocele" in proc else RNG.choice(["Female", "Male"])
    return {"ScheduledDate": day.date().isoformat(), "ScheduledDateTime": sched, "Roomdescription": room,
            "surgeonID": int(surgeon), "SurgicalPriority": prio, "PatientType": kind,
            "ProcedureSpecialtyDescription": SPECIALTY[svc], "SERVICE_CATEGORY": svc,
            "ProcedureDescription": proc.capitalize(), "book_dur": int(booked),
            "AgeGroup": age, "Sex": sex, "AccountType": account}


def make_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    """The trained models' forecasts for every booked case (row_id = position in synthetic_cases.csv)."""
    from forecast import forecast
    x = df.rename(columns={"book_dur": "BookedMinutes"}).assign(PrevPacuCount=0, PrevPacuMinutes=np.nan, SurgicalPriority=5)
    with open(ROOT / "models" / "forecaster.pkl", "rb") as f:
        fc = forecast(x, pickle.load(f))
    fc.insert(0, "row_id", np.arange(len(fc)))
    return fc.round(3)


def let_happen(df: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    """Draw what actually happens: OR minutes, PACU use and stay around each forecast, then the clock."""
    def effect(col, sd):                                           # invented, unknown to the models
        v = df[col].unique()
        return df[col].map(dict(zip(v, np.exp(RNG.normal(0, sd, len(v)))))).to_numpy()

    n = len(df)
    or_min = fc["or_q50"] * effect("ProcedureDescription", .06) * effect("surgeonID", .05) * np.exp(RNG.normal(0, .18, n))
    spread = ((np.log(fc["pacu_q80"] / fc["pacu_q50"]) / .8416 + np.log(fc["pacu_q90"] / fc["pacu_q50"]) / 1.2816) / 2)
    week = pd.to_datetime(df["ScheduledDate"]).dt.isocalendar().week
    busy = week.map({w: np.exp(RNG.normal(0, .05)) for w in week.unique()}).to_numpy(float)     # busier, quieter weeks
    stay = (fc["pacu_q50"] * effect("ProcedureDescription", .10) * effect("surgeonID", .06) * busy
            * np.exp(spread * RNG.normal(0, 1, n))).clip(15, 600)
    to_pacu = RNG.random(n) < fc["p_pacu"]
    ready = stay * (1 - RNG.uniform(.05, .30, n))                  # ready to leave some time before leaving

    df = df.assign(_or=or_min.clip(lower=8).round())
    enter = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for _, g in df.groupby(["ScheduledDate", "Roomdescription"], sort=False):
        clock = None
        for i in [*g.index[g["SurgicalPriority"] == 5], *g.index[g["SurgicalPriority"] != 5]]:   # urgent cases go last
            booked = df.at[i, "ScheduledDateTime"]
            urgent = df.at[i, "SurgicalPriority"] != 5
            if urgent and (clock is None or df.at[i, "Roomdescription"] == "Add On"):
                start = booked
            elif urgent:
                start = clock + pd.Timedelta(minutes=float(RNG.uniform(20, 120)))
            elif clock is None:                                    # the list starts near its booked time
                start = booked + pd.Timedelta(minutes=float(np.clip(RNG.normal(0, 5), -10, 20)))
            else:
                start = clock + pd.Timedelta(minutes=float(np.clip(RNG.normal(20, 5), 10, 45)))
            enter[i] = start.floor("min")
            clock = enter[i] + pd.Timedelta(minutes=df.at[i, "_or"])
    minutes = lambda v: pd.to_timedelta(np.round(v), unit="min")
    df["RoomEnterDateTime"] = enter
    df["RoomExitDateTime"] = enter + minutes(df["_or"])
    df["Cutdatetime"] = enter + minutes((.15 * df["_or"]).clip(lower=3))
    df["Closedatetime"] = df["RoomExitDateTime"] - minutes((.08 * df["_or"]).clip(lower=2))
    arrive = df["RoomExitDateTime"] + minutes(RNG.uniform(3, 12, n))
    df["PacuStartdatetime"] = arrive.where(to_pacu)
    df["PacuReadyDischargeDateTime"] = (arrive + minutes(ready)).where(to_pacu)
    df["PacuEnddatetime"] = (arrive + minutes(stay)).where(to_pacu)
    return df.drop(columns="_or")


def make_decomp_forecasts(fc: pd.DataFrame) -> dict:
    """The model's forecasts with the actual OR minutes put in (actualdur), or with the actual PACU
    use, stay and OR-exit-to-PACU gap put in (actualpacu): which forecast error costs the gain.
    Needs the SCHED_* variables set (main does that) before scheduling is imported."""
    sys.path.insert(0, str(ROOT))
    from scheduling.data import load_cases
    from scheduling.predictions import oracle_predictions
    cases = load_cases()
    act = oracle_predictions(cases)
    act.index = cases["row_id"].to_numpy()                # visit -> its first raw row
    rows = fc["row_id"].isin(act.index)
    a = act.reindex(fc.loc[rows, "row_id"])
    dur, pacu = fc.copy(), fc.copy()
    dur.loc[rows, ["or_q50", "or_mean"]] = a[["or_q50", "or_mean"]].to_numpy()
    cols = ["p_pacu", "pacu_q50", "pacu_q80", "pacu_q90", "pacu_mean", "gap"]
    pacu["gap"] = np.nan
    pacu.loc[rows, cols] = a[cols].to_numpy()
    return {"actualdur": dur, "actualpacu": pacu}


def make_cases() -> tuple[pd.DataFrame, pd.DataFrame]:
    sys.path.insert(0, str(ROOT))
    with open(ROOT / "models" / "input_defaults.pkl", "rb") as f:
        usual_booked = pickle.load(f)["booked_by_procedure"]
    booked = book_cases(TRAIN_DAYS.append(TEST_DAYS), usual_booked)
    fc = make_forecasts(booked)
    return let_happen(booked, fc), fc


def predictor_results(cases: pd.DataFrame):
    """The PACU time predictor applied to the made-up test days, for the app's result pages."""
    sys.path.insert(0, str(ROOT))
    import pipeline as pl
    from train_and_save import load_visits
    with open(ROOT / "models" / "predictor.pkl", "rb") as f:
        predictor = pickle.load(f)
    v = load_visits(cases)
    v = v[v["pacu_ok"] & (v["scheduled"] >= TEST_DAYS[0])]
    out = pl.summarize_test(v["pacu_min"], pl.predict_minutes(v, predictor),
                            pl.benchmark_minutes(v, predictor["benchmark"]), v[pl.SPEC_COL])
    with open(HERE / "results" / "predictor_summary.pkl", "wb") as f:
        pickle.dump(out, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases-only", action="store_true", help="only make the cases and their forecasts")
    a = ap.parse_args()
    (HERE / "derived").mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    cases, fc = make_cases()
    cases.to_csv(HERE / "synthetic_cases.csv", index=False)
    fc.to_csv(HERE / "derived" / "pacu_predictions.csv", index=False)
    print(f"{len(cases)} made-up cases over {cases['ScheduledDate'].nunique()} days")
    if a.cases_only:
        predictor_results(cases)
        return
    env = {"SCHED_DATA_PATH": str(HERE / "synthetic_cases.csv"),
           "SCHED_DERIVED": str(HERE / "derived"), "SCHED_RESULTS": str(HERE / "results")}
    os.environ.update(env)                                  # before scheduling is imported
    for name, df in make_decomp_forecasts(fc).items():
        df.to_csv(HERE / "derived" / f"pacu_predictions_{name}.csv", index=False)
    for f in [*(HERE / "derived").glob("sched_eval_*"), *(HERE / "results").glob("*")]:
        f.unlink()                                          # results are merged by day: start clean

    pred = lambda name="": str(HERE / "derived" / f"pacu_predictions{name}.csv")
    subset = ",".join(d.strftime("%Y-%m-%d") for d in TEST_DAYS
                      if d <= pd.Timestamp(SUBSET_END) and d not in HOLIDAYS)
    svc = ["--param", "block_by=service"]
    all4 = ["--label", "model", "--policies", "actual,current,opt,oracle"]
    runs = {   # result set: evaluate arguments (see scheduling/README.md)
        "service blocks (main)": ["--predictions", pred(), *all4, "--tag", "_service", *svc],
        "surgeon blocks": ["--predictions", pred(), *all4],
        "urgent cases removed": ["--predictions", pred(), *all4, "--tag", "_service_nourgent", "--drop-urgent", *svc],
        "peak + flatness only": ["--predictions", pred(), *all4, "--tag", "_service_peakonly", *svc, "--days", subset,
                                 "--param", "w_overtime=0", "--param", "w_idle=0", "--param", "w_surgeon=0"],
        "actual OR durations": ["--predictions", pred("_actualdur"), "--label", "actualdur", "--policies",
                                "current,opt", "--tag", "_service_decomp", *svc, "--days", subset],
        "actual PACU": ["--predictions", pred("_actualpacu"), "--label", "actualpacu", "--policies", "opt",
                        "--tag", "_service_decomp", *svc, "--days", subset, "--param", "pacu_quantile=pacu_q50"],
    }
    for k, (name, args) in enumerate(runs.items(), 1):
        print(f"\n[{k}/{len(runs)}] {name}", flush=True)
        subprocess.run([sys.executable, "-m", "scheduling.evaluate", *args, "--jobs", "5", "--time-limit", "8"],
                       cwd=ROOT, env={**os.environ, **env}, check=True)
    print(f"\n[combine] sets shown next to the main run", flush=True)
    subprocess.run([sys.executable, "-m", "scheduling.combine_results"], cwd=ROOT,
                   env={**os.environ, **env}, check=True)
    # the March-May runs now live inside the combined sets; the dashboard reads only those
    for tag in ["_service_peakonly", "_service_decomp"]:
        for f in [*(HERE / "derived").glob(f"sched_eval_*_test{tag}.csv"), *(HERE / "results").glob(f"*_test{tag}.*")]:
            f.unlink()
    for name in ["actualdur", "actualpacu"]:
        (HERE / "derived" / f"pacu_predictions_{name}.csv").unlink()
    predictor_results(cases)


if __name__ == "__main__":
    main()

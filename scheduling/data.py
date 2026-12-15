"""
scheduling/data.py  -  Raw CSV -> one row per OR visit ("case").

The loader accepts exports with two common quirks (the made-up cases have neither):
* rows that share (EncounterID, ScheduledDateTime, RoomEnterDateTime, Roomdescription,
  ProcedureDescription) are copies of one OR visit and are collapsed to one case;
* timestamps a day off around midnight are repaired (counted in `cases.attrs["repairs"]`): an exit
  more than 12 h before the entry moves to the next day, and OR times move a day when the PACU
  arrival is 23-25 h after the exit.

Case identifier: `case_id` = `row_id` of the visit's first raw row (0-based raw CSV row
position), so it joins to the prediction file's `row_id`.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

TIME_COLS = {
    "ScheduledDateTime": "sched", "RoomEnterDateTime": "enter", "RoomExitDateTime": "exit",
    "Cutdatetime": "cut", "Closedatetime": "close", "PacuStartdatetime": "pacu_start",
    "PacuEnddatetime": "pacu_end", "PacuReadyDischargeDateTime": "pacu_ready",
}
VISIT_KEY = ["EncounterID", "ScheduledDateTime", "RoomEnterDateTime", "Roomdescription",
             "ProcedureDescription"]
DAY = pd.Timedelta(days=1)


def read_raw(path=C.DATA_PATH) -> pd.DataFrame:
    """The raw CSV with string labels stripped (some end in '\\r\\n') and a 0-based row_id."""
    df = pd.read_csv(path, low_memory=False, encoding="cp1252")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string").str.strip()
    df.insert(0, "row_id", np.arange(len(df)))
    return df


def _minutes(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a - b).dt.total_seconds() / 60


def period_of(day: pd.Series) -> pd.Series:
    out = pd.Series("other", index=day.index)
    out[day < pd.Timestamp(C.CUTOFF)] = "train"
    out[(day >= pd.Timestamp(C.TEST_START)) & (day <= pd.Timestamp(C.TEST_END))] = "test"
    return out


def build_cases(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per OR visit with repaired timestamps, durations and flags."""
    df = raw.copy()
    for c in TIME_COLS:
        df[c] = pd.to_datetime(df[c], errors="coerce")

    # Collapse copies of the same OR visit (see module docstring)
    grp = df.groupby(VISIT_KEY, dropna=False, sort=False)
    df["n_rows"] = grp["row_id"].transform("size")
    df["row_ids"] = grp["row_id"].transform(lambda s: ";".join(map(str, sorted(s))))
    # Cut/close: in a collapsed visit keep a pair that lies inside this visit's room time
    inside = ((df["Cutdatetime"] >= df["RoomEnterDateTime"]) &
              (df["Closedatetime"] <= df["RoomExitDateTime"]) &
              (df["Cutdatetime"] <= df["Closedatetime"]))
    df["_inside"] = inside | (df["n_rows"] == 1)
    df = df.sort_values(["_inside", "row_id"], ascending=[False, True])
    first = df.drop_duplicates(VISIT_KEY, keep="first").copy()
    bad_pair = ~first["_inside"]
    first.loc[bad_pair, ["Cutdatetime", "Closedatetime"]] = pd.NaT
    first["row_id"] = first["row_ids"].str.split(";").str[0].astype(int)
    first = first.sort_values("row_id").reset_index(drop=True)

    out = pd.DataFrame({
        "case_id": first["row_id"].to_numpy(),
        "row_id": first["row_id"].to_numpy(),
        "row_ids": first["row_ids"].to_numpy(),
        "n_rows": first["n_rows"].to_numpy(),
        "EncounterID": first["EncounterID"].to_numpy(),
        "UnitID": first["UnitID"].to_numpy(),
    })
    for raw_c, new_c in TIME_COLS.items():
        out[new_c] = first[raw_c].to_numpy()
    out["day"] = pd.to_datetime(first["ScheduledDate"], errors="coerce").to_numpy()
    out["room"] = first["Roomdescription"].astype(str).to_numpy()
    out["surgeon"] = first["surgeonID"].astype("Int64").astype(str).to_numpy()
    out["priority"] = pd.to_numeric(first["SurgicalPriority"], errors="coerce").to_numpy()
    out["patient_type"] = first["PatientType"].astype(str).to_numpy()
    out["specialty"] = first["ProcedureSpecialtyDescription"].astype(str).to_numpy()
    out["service"] = first["SERVICE_CATEGORY"].fillna("NA").astype(str).to_numpy()   # surgeon's service
    out["procedure"] = first["ProcedureDescription"].astype(str).to_numpy()
    out["book_dur"] = pd.to_numeric(first["book_dur"], errors="coerce").to_numpy()

    # Timestamp repairs
    rep = {}
    fix1 = _minutes(out["exit"], out["enter"]) < -720
    out.loc[fix1, "exit"] += DAY
    rep["exit_date_rolled_over"] = int(fix1.sum())
    g = _minutes(out["pacu_start"], out["exit"])
    fix2 = (g >= 1380) & (g <= 1500)
    out.loc[fix2, ["enter", "exit"]] += DAY
    for c in ["cut", "close"]:   # move cut/close with the room times if they were a day behind
        lag = _minutes(out["enter"], out[c])
        out.loc[fix2 & (lag > 720), c] += DAY
    rep["or_times_moved_to_next_day"] = int(fix2.sum())

    out["or_min"] = _minutes(out["exit"], out["enter"])
    out["or_valid"] = out["or_min"].between(1, 1440)
    out["ready_out_of_order"] = (out["pacu_ready"] < out["pacu_start"]) | (out["pacu_ready"] > out["pacu_end"])
    out["recovery_min"] = _minutes(out["pacu_ready"], out["pacu_start"])
    out["delay_min"] = _minutes(out["pacu_end"], out["pacu_ready"])
    out["pacu_end_actual"] = out["pacu_end"]
    if C.pacu_time() == "recovery":
        # The bed is freed when the patient is ready (see config.pacu_time)
        ready_ok = out["pacu_ready"].notna() & ~out["ready_out_of_order"].fillna(False).astype(bool)
        out.loc[ready_ok, "pacu_end"] = out.loc[ready_ok, "pacu_ready"]
        rep["pacu_end_set_to_ready"] = int(ready_ok.sum())
    out["pacu_min"] = _minutes(out["pacu_end"], out["pacu_start"])
    out["has_pacu_times"] = out["pacu_start"].notna() & out["pacu_end"].notna()
    out["has_pacu"] = out["has_pacu_times"] & (out["pacu_min"] > 0) & (out["pacu_min"] <= C.MAX_PACU_MIN)
    out["gap_pacu"] = _minutes(out["pacu_start"], out["exit"])
    out["late_min"] = _minutes(out["enter"], out["sched"])
    rep["pacu_times_but_invalid_length"] = int((out["has_pacu_times"] & ~out["has_pacu"]).sum())

    out["weekday"] = out["day"].dt.dayofweek
    out["period"] = period_of(out["day"])

    # Movable = an elective case on the day's regular elective list (re-sequenceable)
    sched_h = out["sched"].dt.hour + out["sched"].dt.minute / 60
    enter_h = out["enter"].dt.hour + out["enter"].dt.minute / 60
    out["movable"] = (
        out["priority"].eq(5) & out["room"].ne("Add On") & out["weekday"].lt(5)
        & out["or_valid"] & out["enter"].notna()
        & (out["enter"].dt.normalize() == out["day"])
        & sched_h.between(7, 17, inclusive="left") & enter_h.between(6, 20, inclusive="left")
    )

    # Realised turnover before each case: gap from the previous case's exit in the same
    # room on the same day (any case, movable or not). NaN for the first case of a room-day.
    o = out[out["enter"].notna() & out["or_valid"]].sort_values(["day", "room", "enter"])
    prev_exit = o.groupby(["day", "room"])["exit"].shift()
    out["turn_before"] = _minutes(o["enter"], prev_exit).reindex(out.index)
    out.attrs["repairs"] = rep
    return out


@lru_cache(maxsize=2)
def _cached(path: str, pacu_time: str) -> pd.DataFrame:
    return build_cases(read_raw(path))


def load_cases(path=C.DATA_PATH) -> pd.DataFrame:
    """One row per OR visit (see build_cases). Cached per process and PACU-time setting
    (config.pacu_time); returns a copy."""
    df = _cached(str(path), C.pacu_time())
    out = df.copy()
    out.attrs = dict(df.attrs)
    return out


def day_cases(cases: pd.DataFrame, day) -> pd.DataFrame:
    """All cases scheduled on `day` (movable and fixed)."""
    return cases[cases["day"] == pd.Timestamp(day)].copy()


def planned_turnover(cases: pd.DataFrame, default: float = 25.0) -> dict:
    """Median turnover (minutes) between consecutive movable cases per room, training period."""
    t = cases[cases["movable"] & (cases["period"] == "train")]
    tb = t["turn_before"].where(t["turn_before"].between(0, 120))
    med = tb.groupby(t["room"]).median().round().to_dict()
    return {**{r: default for r in cases["room"].unique()}, **{k: float(v) for k, v in med.items()}}

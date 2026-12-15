"""
powerbi/export_tables.py  -  The tables the Power BI dashboard loads (CSV, UTF-8).

Reads the same scheduling results as the Streamlit dashboard, through dashboard/core.py, so both
show the same numbers. All cases are made up (demo/make_demo.py).

    python powerbi/export_tables.py              # -> powerbi/data_demo/

Tables (one CSV each):
    ResultSet    result sets (service blocks, surgeon blocks, ...), with their period
    Schedule     one row per result set x schedule (current practice, our model, hindsight, ...)
    Calendar     test-period weekdays with week, weekday and month
    Room, Service
    Blocks       service blocks of the main result set (the calendar)
    Cases        the blocks' cases: forecasts, what happened, and both timelines in hours of the day
    Census       patients in PACU through each day, as it happened and with our model
                 (only the minutes where the count changes, two rows per change, so lines step)
    DayResults   per result set, schedule and day: PACU peak, within-day variance, room time past 15:30
    Summary      per result set and schedule: the evaluation's averages and 95% intervals
    Coverage     share of days whose PACU peak fits in a given number of beds
    TimeOfDay    average patients in PACU by time of day (15-minute steps)
    BusyDays     our model's change in the daily peak, by how busy the day was under current practice
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MAIN = "service"
SCHEDULE_PAGE = {"actual": "As it happened", "opt_model": "Our model"}   # the Schedule page's two orders


def _blend(hex_color: str, alpha: float, bg: str) -> str:
    """Opaque colour of hex_color drawn at opacity alpha over bg (Power BI wants plain hex)."""
    f = [int(hex_color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    b = [int(bg.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(alpha * x + (1 - alpha) * y):02x}" for x, y in zip(f, b))


def _hours(t: pd.Series, day: pd.Series) -> pd.Series:
    return ((pd.to_datetime(t) - pd.to_datetime(day)).dt.total_seconds() / 3600).round(4)


def _steps(values: np.ndarray) -> np.ndarray:
    """Minutes to keep so a straight-line chart draws the step function: the first and last
    minute, and for each change the minute before and the minute of the change."""
    chg = np.flatnonzero(np.diff(values)) + 1
    keep = np.unique(np.concatenate([[0, len(values) - 1], chg - 1, chg]))
    return keep


def export(out: Path):
    import core
    from page_metrics import BANDS, FOCUS

    out.mkdir(parents=True, exist_ok=True)
    written = {}

    def save(name, df):
        df = df.copy()
        for col in ["Date", "Week start", "Month start"]:        # date-only columns as plain dates
            if col in df.columns:
                df[col] = pd.to_datetime(df[col]).dt.strftime("%Y-%m-%d")
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8", date_format="%Y-%m-%d %H:%M:%S")
        written[name] = len(df)

    sets = core.available_scenarios()

    # ── Result sets and schedules ───────────────────────────────────────────────
    rs_rows, sch_rows = [], []
    for k, key in enumerate(sets):
        sc = core.SCENARIOS[key]
        S, D = core.summary(sc["tag"]), core.days_table(sc["tag"])
        days = D["day"].drop_duplicates()
        rs_rows.append({"ResultSetKey": key, "Result set": sc["name"], "About": sc["about"], "Sort": k,
                        "Period": f"{days.size} weekdays · {days.min():%b %Y} – {days.max():%b %Y}",
                        "Data": "Demo · made-up cases"})
        names = {**core.LABELS, **sc.get("labels", {})}
        focus = FOCUS.get(key, ["current", "opt_model", "oracle"])
        for p in S.index:
            sch_rows.append({"ScheduleKey": f"{key}|{p}", "ResultSetKey": key, "Policy": p,
                             "Schedule": names.get(p, p), "Colour": core.POLICY_COLORS.get(p, "#95A5A6"),
                             "Sort": core.POLICY_ORDER.index(p) if p in core.POLICY_ORDER else 99,
                             "Focus": int(p in focus)})
    save("ResultSet", pd.DataFrame(rs_rows))
    schedules = pd.DataFrame(sch_rows)
    save("Schedule", schedules)

    # ── Per-day results, summary, coverage, time of day, busy days ──────────────
    day_rows, sum_rows, cov_rows, tod_rows, busy_rows = [], [], [], [], []
    for key in sets:
        sc = core.SCENARIOS[key]
        S, D = core.summary(sc["tag"]), core.days_table(sc["tag"])
        d = D[D["policy"].isin(S.index)].copy()
        day_rows.append(pd.DataFrame({
            "ScheduleKey": key + "|" + d["policy"], "Date": d["day"], "Peak": d["peak"].astype(int),
            "Within-day variance": d["var_7_21"].round(4), "Room min past 15:30": d["overtime_min"].round(2),
            "Bed hours": d["bed_hours"].round(3)}))
        s = S.reset_index()
        sum_rows.append(pd.DataFrame({
            "ScheduleKey": key + "|" + s["policy"], "Days": s["days"].astype(int),
            "Average peak": s["peak_mean"], "Peak SD": s["peak_sd"], "Highest peak": s["peak_max"],
            "Beds 95% of days": s["beds_95pct_days"], "Beds busiest day": s["beds_100pct_days"],
            "Within-day variance": s["var_7_21_mean"], "Bed hours per day": s["bed_hours_mean"],
            "Minutes above 8 beds": s["min_above_8_mean"], "Room min past 15:30": s["overtime_min_mean"],
            "Change in average peak": s["d_peak_mean"], "Change CI low": s["d_peak_ci_lo"],
            "Change CI high": s["d_peak_ci_hi"], "Days lower": s["days_lower"], "Days higher": s["days_higher"]}))
        peaks = D.pivot(index="day", columns="policy", values="peak")
        focus = [p for p in FOCUS.get(key, ["current", "opt_model", "oracle"]) if p in S.index]
        lo, hi = int(peaks[focus].min().min()) - 1, int(peaks[focus].max().max()) + 1
        for p in focus:
            v = peaks[p].dropna().to_numpy()
            for b in range(max(lo, 0), hi + 1):
                cov_rows.append({"ScheduleKey": f"{key}|{p}", "Beds": b, "Share of days covered": float((v <= b).mean())})
        prof = core.tod(sc["tag"])
        for p in focus:
            if p in prof.columns:
                tod_rows.append(pd.DataFrame({"ScheduleKey": f"{key}|{p}", "Time": prof.index.strftime("%H:%M"),
                                              "Patients in PACU": prof[p].round(4).to_numpy()}))
        chg = peaks["opt_model"] - peaks["current"]
        for k, (lab, lo_b, hi_b) in enumerate(BANDS):
            sel = chg[peaks["current"].between(lo_b, hi_b)].dropna()
            if len(sel):
                m, l, h = core.boot_ci(sel)
                busy_rows.append({"ResultSetKey": key, "Band": lab, "Band sort": k, "Change in peak": m,
                                  "CI low": l, "CI high": h, "Days": len(sel)})
    day_results = pd.concat(day_rows, ignore_index=True)
    save("DayResults", day_results)
    save("Summary", pd.concat(sum_rows, ignore_index=True))
    save("Coverage", pd.DataFrame(cov_rows))
    save("TimeOfDay", pd.concat(tod_rows, ignore_index=True))
    save("BusyDays", pd.DataFrame(busy_rows))

    # ── Dates, rooms, services ──────────────────────────────────────────────────
    dates = pd.Series(sorted(day_results["Date"].unique()))
    dt = pd.DataFrame({"Date": pd.to_datetime(dates)})
    dt["Day"] = dt["Date"].dt.strftime("%a %d %b").str.replace(" 0", " ", regex=False)
    dt["Weekday"] = dt["Date"].dt.strftime("%a")
    dt["Weekday number"] = dt["Date"].dt.dayofweek + 1
    dt["Week start"] = dt["Date"] - pd.to_timedelta(dt["Date"].dt.dayofweek, unit="D")
    dt["Week"] = "Week of " + dt["Week start"].dt.strftime("%d %b %Y").str.lstrip("0")
    dt["Month start"] = dt["Date"].dt.to_period("M").dt.to_timestamp()
    dt["Month"] = dt["Date"].dt.strftime("%b %Y")
    save("Calendar", dt)

    blocks = core.blocks()
    save("Room", pd.DataFrame({"Room": core.ROOMS, "Room label": [r.replace("OR ", "") for r in core.ROOMS],
                               "Room sort": range(1, len(core.ROOMS) + 1)}))
    svc = sorted(set(blocks["service"]) | set(core.SERVICE_COLORS))
    save("Service", pd.DataFrame({
        "Service": svc, "Service name": [core.SERVICE_NAMES.get(s, s.title()) for s in svc],
        "Colour": [core.service_color(s) for s in svc],
        "Tint": [_blend(core.service_color(s), core.BLOCK_TINT, core.BG) for s in svc]}))

    # ── Blocks and their cases (main result set) ────────────────────────────────
    b = blocks.sort_values(["day", "room", "booked_start"]).copy()
    save("Blocks", pd.DataFrame({
        "BlockID": b["block_id"], "Date": b["day"], "Room": b["room"], "Service": b["service"],
        "Surgeons": b["surgeons"], "Cases": b["n_cases"], "PACU cases": b["n_pacu"],
        "Booked start": b["booked_start"], "Booked end": b["booked_end"], "Reordered": b["reordered"],
        "Label": b["service"] + " " + b["n_cases"].astype(str) + np.where(b["reordered"], " ↻", "")}))

    res = core.results(core.MAIN_TAG)
    cur = res[(res["policy"] == "current") & res["movable"]][["case_id", "day", "room", "block"]]
    act = res[res["policy"] == "actual"].set_index("case_id")
    opt = res[res["policy"] == "opt_model"].set_index("case_id")
    c = core.cases().set_index("case_id")
    ids = cur["case_id"].to_numpy()
    cs = pd.DataFrame({
        "CaseID": ids, "BlockID": [f"{pd.Timestamp(d):%Y-%m-%d}|{r}|{int(k)}" for d, r, k in
                                   zip(cur["day"], cur["room"], cur["block"])],
        "Date": pd.to_datetime(cur["day"]).to_numpy(), "Room": cur["room"].to_numpy(),
        "Service": c.loc[ids, "service"].to_numpy(),
        "Procedure": c.loc[ids, "procedure"].fillna("Unknown procedure").str.capitalize().to_numpy(),
        "Surgeon": c.loc[ids, "surgeon"].astype(str).to_numpy(),
        "Booked start": c.loc[ids, "sched"].to_numpy(), "Booked OR min": c.loc[ids, "book_dur"].to_numpy(),
        "Predicted OR min": opt.loc[ids, "pred_or_min"].round(1).to_numpy(),
        "Actual OR min": c.loc[ids, "or_min"].round(1).to_numpy(),
        "Chance of PACU": opt.loc[ids, "p_pacu"].round(3).to_numpy(),
        "Predicted PACU min": opt.loc[ids, "pred_pacu_min"].round(1).to_numpy(),
        "Went to PACU": c.loc[ids, "has_pacu"].astype(bool).to_numpy(),
        "Actual PACU min": c.loc[ids, "pacu_min"].where(c.loc[ids, "has_pacu"].astype(bool)).round(1).to_numpy(),
    })
    for tag, src in [("Happened", act), ("Model", opt)]:
        r = src.loc[ids]
        pacu = r["has_pacu"].astype(bool).to_numpy()
        start, end = _hours(r["sim_start"], r["day"]), _hours(r["sim_end"], r["day"])
        ps = _hours(r["sim_pacu_start"], r["day"]).where(pacu)
        pe = _hours(r["sim_pacu_end"], r["day"]).where(pacu)
        cs[f"{tag} start h"] = start.to_numpy()
        cs[f"{tag} OR h"] = (end - start).round(4).to_numpy()
        cs[f"{tag} gap h"] = (ps - end).clip(lower=0).round(4).to_numpy()
        cs[f"{tag} PACU h"] = (pe - ps).round(4).to_numpy()
        cs[f"{tag} OR end"] = r["sim_end"].to_numpy()
    # positions and letters within the room-day (the Power BI detail view is a room-day)
    g = cs.groupby(["Date", "Room"])
    cs["Booked position"] = g["Booked start"].rank(method="first").astype(int)
    cs["Happened position"] = g["Happened start h"].rank(method="first").astype(int)
    cs["Model position"] = g["Model start h"].rank(method="first").astype(int)
    cs["Case"] = [chr(64 + i) for i in cs["Booked position"]]
    cs["Case label"] = cs["Case"] + " · " + cs["Procedure"].str.slice(0, 34)
    save("Cases", cs.sort_values(["Date", "Room", "Booked position"]))

    # ── PACU census through each day (main result set) ─────────────────────────
    rows = []
    for day in sorted(pd.to_datetime(cur["day"].unique())):
        cen = core.day_census(day, tuple(SCHEDULE_PAGE))
        for p, label in SCHEDULE_PAGE.items():
            v = cen[p].to_numpy()
            k = _steps(v)
            rows.append(pd.DataFrame({"Date": day, "Schedule": label, "Time": cen.index[k], "Patients": v[k]}))
    save("Census", pd.concat(rows, ignore_index=True))

    print(f"made-up demo tables -> {out}")
    for k, n in written.items():
        print(f"  {k:<11} {n:>7,} rows")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data_demo"), help="output folder")
    out = Path(ap.parse_args().out)
    logging.disable(logging.WARNING)                   # Streamlit's "no runtime" notes from the cached loaders
    sys.path[:0] = [str(ROOT), str(ROOT / "dashboard")]
    export(out)


if __name__ == "__main__":
    main()

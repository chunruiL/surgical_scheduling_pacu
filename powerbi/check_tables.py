"""
powerbi/check_tables.py  -  Checks the Power BI tables before opening the project in Power BI.

1. The saved model (PACU Dashboard.SemanticModel) against the tables: the same columns, every value
   readable as its column's type, unique keys on the lookup side of each relationship, no fact rows whose
   key is missing from its lookup table, and one sort value per value for every "sort by column".
2. The DAX measures, re-done here in pandas the same way (same filters, same 95%-of-days rule),
   against the evaluation's own summary (Summary.csv, from scheduling/evaluate.py).
3. The PACU census rows: their daily peak must equal DayResults' peak.
4. The tables packed inside the model are the same as data_demo/ (if not, rerun update_data.py).
5. Fixed names used in the visuals (schedules, result set, opening week) exist in the tables.

    python powerbi/check_tables.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from update_data import NAME, OPEN_WEEK, tables, unpack  # noqa: E402

REF = r"('[^']+'|[^.\s]+)"


def model():
    """(columns, relationships) of the saved model: {table: [(column, type, sort-by column)]},
    [(from table, from column, to table, to column)]."""
    bare = lambda x: x.strip().strip("'")
    cols = {}
    for name, f in tables(HERE).items():
        cols[name] = []
        for part in re.split(r"\n\t(?=column |measure |partition |annotation )", f.read_text(encoding="utf-8-sig"))[1:]:
            if part.startswith("column "):
                prop = dict(re.findall(r"\n\t\t(\w+): ([^\r\n]+)", part))
                cols[name].append((prop["sourceColumn"].strip(), prop["dataType"].strip(),
                                   bare(prop["sortByColumn"]) if "sortByColumn" in prop else None))
    rel = (HERE / f"{NAME}.SemanticModel" / "definition" / "relationships.tmdl").read_text(encoding="utf-8-sig")
    pairs = re.findall(rf"fromColumn: {REF}\.([^\r\n]+)\r?\n\ttoColumn: {REF}\.([^\r\n]+)", rel)
    assert len(pairs) == rel.count("relationship "), "a relationship was not read"
    return cols, [tuple(map(bare, p)) for p in pairs]


def readable(v: pd.Series, kind: str) -> bool:
    """Every filled value can be read as the column's type (the CSV's text, as Power Query gets it)."""
    v = v[v.ne("")]
    if kind == "int64":
        return v.str.fullmatch(r"-?\d+(\.0+)?").all()
    if kind == "double":
        return pd.to_numeric(v, errors="coerce").notna().all()
    if kind == "dateTime":
        clock = v.str.fullmatch(r"([01]\d|2[0-3]):[0-5]\d(:[0-5]\d)?")           # a time of day, else a date
        return (clock | pd.to_datetime(v.where(~clock), format="ISO8601", errors="coerce").notna()).all()
    return v.str.lower().isin(["true", "false"]).all() if kind == "boolean" else True


problems = []


def _compared(o):
    """Text values that a visual compares a column with (filters, slicer choices, colours per series)."""
    if isinstance(o, dict):
        for key in ("Comparison", "In"):
            if key in o:
                yield from re.findall(r"""\"Value\": \"'((?:[^'\"]|'')*)'\"""", json.dumps(o[key], ensure_ascii=False))
        for v in o.values():
            yield from _compared(v)
    elif isinstance(o, list):
        for v in o:
            yield from _compared(v)


def check(ok: bool, what: str):
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        problems.append(what)


def beds_95(peaks) -> int:
    """The DAX measure: smallest p with at least 95% of days at or below p."""
    v = np.asarray(peaks)
    return int(min(p for p in v if (v <= p).sum() >= 0.95 * len(v)))


def main(folder: Path):
    TABLES, RELATIONSHIPS = model()
    t = {name: pd.read_csv(folder / f"{name}.csv") for name in TABLES}
    text = {name: pd.read_csv(folder / f"{name}.csv", dtype=str, keep_default_na=False) for name in TABLES}
    print(f"tables in {folder}")

    print("columns")
    for name, cols in TABLES.items():
        differ = set(t[name].columns) ^ {c for c, _, _ in cols}
        check(not differ, f"{name}: the model's columns {sorted(differ) or ''}")
        bad = [c for c, kind, _ in cols if c in text[name] and not readable(text[name][c], kind)]
        check(not bad, f"{name}: values fit the column types {bad or ''}")

    print("relationships")
    for ft, fc, tt, tc in RELATIONSHIPS:
        check(t[tt][tc].is_unique, f"{tt}.{tc} unique (one side of {ft}.{fc})")
        orphans = set(t[ft][fc].dropna()) - set(t[tt][tc])
        check(not orphans, f"{ft}.{fc} -> {tt}.{tc}: every key found ({len(orphans)} missing)")

    print("sort by column")
    for name, cols in TABLES.items():
        for c, _, by in cols:
            if by:
                check(t[name].groupby(c)[by].nunique().max() == 1, f"{name}.{c} sorted by {by}: one sort value each")

    print("measures against the evaluation summary")
    day = t["DayResults"].merge(t["Schedule"], on="ScheduleKey")
    summ = t["Summary"].merge(t["Schedule"], on="ScheduleKey")
    for rs in t["ResultSet"]["ResultSetKey"]:
        d, s = day[day["ResultSetKey"] == rs], summ[summ["ResultSetKey"] == rs].set_index("Policy")
        peaks = d.pivot(index="Date", columns="Policy", values="Peak")
        name = t["ResultSet"].set_index("ResultSetKey").loc[rs, "Result set"]
        for p in peaks.columns:
            v = peaks[p].dropna()
            ok = (abs(v.mean() - s.loc[p, "Average peak"]) < 1e-9 and beds_95(v) == s.loc[p, "Beds 95% of days"]
                  and v.max() == s.loc[p, "Beds busiest day"])
            check(ok, f"{name} · {p}: average {v.mean():.2f}, beds 95% {beds_95(v)}, busiest {v.max()}")
        both = peaks[["opt_model", "current"]].dropna()
        lower = (both["opt_model"] < both["current"]).mean()
        check(abs(lower - s.loc["opt_model", "Days lower"]) < 1e-9, f"{name}: days lowered {lower:.0%}")
        chg = peaks["opt_model"].mean() - peaks["current"].mean()
        check(abs(chg - s.loc["opt_model", "Change in average peak"]) < 1e-9, f"{name}: change {chg:+.2f}")
        for col, scol in [("Within-day variance", "Within-day variance"), ("Room min past 15:30", "Room min past 15:30")]:
            m = d[d["Policy"] == "opt_model"][col].mean()
            check(abs(m - s.loc["opt_model", scol]) < 1e-3, f"{name}: {col.lower()} {m:.2f}")

    print("schedule page")
    blocks, cases, census = t["Blocks"], t["Cases"], t["Census"]
    main_peaks = day[day["ResultSetKey"] == "service"].pivot(index="Date", columns="Policy", values="Peak")
    gaps = [abs(g["Patients"].max() - main_peaks.loc[date, {"As it happened": "actual", "Our model": "opt_model"}[sched]])
            for (date, sched), g in census.groupby(["Date", "Schedule"])]
    off = sum(x > 0 for x in gaps)
    # The census comes from dashboard/core.day_census, the peaks from the evaluation: allow a 1-bed
    # difference on at most 1% of days.
    check(max(gaps) <= 1 and off <= 0.01 * len(gaps),
          f"census: highest count equals the day's PACU peak ({off} of {len(gaps)} day-schedules differ, "
          f"by at most {max(gaps)} bed)")
    check(blocks["BlockID"].is_unique and set(cases["BlockID"]) <= set(blocks["BlockID"]), "cases belong to known blocks")
    wk = t["Calendar"][t["Calendar"]["Week"] == OPEN_WEEK]["Date"]
    if len(wk):
        b = blocks[blocks["Date"].isin(wk)]
        p = main_peaks.loc[list(wk)]
        print(f"  {OPEN_WEEK}: {len(b)} blocks, {int(b['Reordered'].sum())} reordered, average peak "
              f"{p['actual'].mean():.1f} → {p['opt_model'].mean():.1f}, highest {p['actual'].max()} → {p['opt_model'].max()}")
    print("the saved project")
    stale = [name for name, f in tables(HERE).items() if unpack(f) != (folder / f"{name}.csv").read_bytes()]
    check(not stale, f"tables packed inside the model are the same as data_demo/ {stale or ''}")
    known = {str(v) for name in ["Schedule", "ResultSet", "Calendar", "Census"]
             for c in t[name].select_dtypes(exclude="number") for v in t[name][c].unique()}
    used = set()
    for f in (HERE / f"{NAME}.Report" / "definition" / "pages").rglob("visual.json"):
        visual = json.loads(f.read_text(encoding="utf-8-sig"))
        used |= set(_compared(visual))
    check(used and used <= known, f"{len(used)} names fixed in the visuals exist in the tables {sorted(used - known) or ''}")
    print("\n" + ("all checks passed" if not problems else f"{len(problems)} problem(s)"))
    return not problems


if __name__ == "__main__":
    ok = main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data_demo")
    sys.exit(0 if ok else 1)

"""
scheduling/schedule.py  -  Schedule tables: current practice, compact plans, a simple rule.

A schedule is a DataFrame with one row per case of the day:
    case_id, day, room, surgeon, block, seq, movable, priority, specialty, procedure,
    planned_start, planned_end            OR room time (Timestamp)
    pred_or_min, p_pacu, pred_pacu_min    predictions used to plan
    planned_pacu_start, planned_pacu_end  predicted PACU window (NaT if not planned)
    policy
Movable cases = priority-5 ("Scheduled Cases") on the weekday elective list (see data.py).
Fixed cases (priority 0-4, add-on room, off-hours) keep their actual room times in every policy
and are never planned with predictions; their actual room time is blocked in their room.
`seq` is the position of a movable case within its room; `block` numbers the runs of
consecutive cases by the same surgeon (or, with params block_by="service", the same
SERVICE_CATEGORY) in the room's booked order.
"""

import numpy as np
import pandas as pd

from . import config as C
from .data import load_cases

COLS = ["case_id", "day", "room", "surgeon", "block", "seq", "movable", "priority", "specialty",
        "procedure", "planned_start", "planned_end", "pred_or_min", "p_pacu", "pred_pacu_min",
        "planned_pacu_start", "planned_pacu_end", "policy"]


def merge_params(params: dict | None) -> dict:
    return {**C.DEFAULT_PARAMS, **(params or {})}


def tmin(ts: pd.Series, day: pd.Timestamp) -> np.ndarray:
    """Minutes after the day's midnight."""
    return ((pd.to_datetime(ts) - day) / pd.Timedelta(minutes=1)).to_numpy(dtype=float)


def at(day: pd.Timestamp, minutes) -> pd.Series:
    return day + pd.to_timedelta(pd.Series(minutes, dtype=float), unit="min")


def with_blocks(mv: pd.DataFrame, by: str = "surgeon") -> pd.DataFrame:
    """Booked order within each room and blocks: runs of consecutive cases with the same
    surgeon (by="surgeon") or the same SERVICE_CATEGORY (by="service") in the room's booked order."""
    if by not in ("surgeon", "service"):
        raise ValueError(f"block_by must be 'surgeon' or 'service', not {by!r}")
    mv = mv.sort_values(["room", "sched", "case_id"]).copy()
    mv["booked_seq"] = mv.groupby("room").cumcount()
    chg = mv[by].ne(mv.groupby("room")[by].shift())
    mv["block"] = chg.astype(int).groupby(mv["room"]).cumsum() - 1
    mv["block_release"] = mv.groupby(["room", "block"])["sched"].transform("min")
    return mv


def attach_predictions(mv: pd.DataFrame, preds: pd.DataFrame, params: dict, turnover: dict) -> pd.DataFrame:
    """Planned OR minutes, PACU probability/length/quantiles and planned turnover."""
    mv = mv.copy()
    p = preds.reindex(mv["case_id"].to_numpy())
    orc = params["or_col"] if params["or_col"] in p.columns else "or_q50"
    mv["pred_or_min"] = np.where(p[orc].notna(), p[orc], mv["book_dur"]).astype(float)
    mv["p_pacu"] = p["p_pacu"].fillna(1.0).to_numpy()
    for c in ["pacu_q50", "pacu_q80", "pacu_q90", "pacu_mean"]:
        mv[c] = p[c].to_numpy()
    q = params["pacu_quantile"]
    mv["pred_pacu_min"] = mv[q if q in mv.columns else "pacu_q50"].astype(float)
    mv["plan_gap"] = p["gap"].to_numpy() if "gap" in p.columns else float(params["plan_gap"])
    mv["turn_plan"] = mv["room"].map(turnover).fillna(25.0).astype(float)
    return mv


def blocked_intervals(day_cases: pd.DataFrame) -> dict:
    """{room: [(start_min, end_min), ...]} actual room time of the day's fixed cases."""
    f = day_cases[~day_cases["movable"] & day_cases["enter"].notna() & day_cases["or_valid"]]
    if f.empty:
        return {}
    day = pd.Timestamp(day_cases["day"].iloc[0])
    a, b = tmin(f["enter"], day), tmin(f["exit"], day)
    out = {}
    for r, x, y in sorted(zip(f["room"], a, b), key=lambda z: z[1]):
        out.setdefault(r, []).append((float(x), float(y)))
    return out


def defer(t: float, dur: float, intervals, turn: float) -> float:
    """Earliest start >= t such that [start, start + dur) avoids every blocked interval
    (a case pushed past an interval starts `turn` minutes after it)."""
    moved = True
    while moved:
        moved = False
        for a, b in intervals:
            if t < b and t + dur > a:
                t, moved = b + turn, True
    return t


def compact_times(mv: pd.DataFrame, order_col: str = "seq", idle_start: str | None = None,
                  blocked: dict | None = None) -> pd.DataFrame:
    """Planned times when each room runs its cases in `order_col` order back to back
    (planned turnover between cases), never starting a surgeon block before its booked start
    and never overlapping a blocked interval of the room (fixed urgent/add-on cases).
    If idle_start is given (minutes column), a case also never starts before it."""
    mv = mv.sort_values(["room", order_col]).copy()
    day = mv["day"].iloc[0]
    rel = tmin(mv["block_release"], day)
    blocked = blocked or {}
    start = np.zeros(len(mv))
    cursor, last_room, last_block = 0.0, None, None
    for k, (room, blk, dur, turn) in enumerate(zip(mv["room"], mv["block"], mv["pred_or_min"], mv["turn_plan"])):
        if room != last_room:
            cursor = rel[k]
        elif blk != last_block:
            cursor = max(cursor, rel[k])
        if idle_start is not None:
            cursor = max(cursor, mv[idle_start].iloc[k])
        cursor = defer(cursor, dur, blocked.get(room, []), turn)
        start[k] = cursor
        cursor = cursor + dur + turn
        last_room, last_block = room, blk
    mv["planned_start"] = at(day, np.round(start)).to_numpy()          # whole minutes for display
    mv["planned_end"] = (mv["planned_start"] + pd.to_timedelta(mv["pred_or_min"].round(), unit="min")).to_numpy()
    mv["seq"] = mv.groupby("room").cumcount()
    return add_pacu_window(mv)


def add_pacu_window(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    gap = s["plan_gap"] if "plan_gap" in s.columns else C.DEFAULT_PARAMS["plan_gap"]
    s["planned_pacu_start"] = s["planned_end"] + pd.to_timedelta(np.round(gap), unit="min")
    s["planned_pacu_end"] = s["planned_pacu_start"] + pd.to_timedelta(s["pred_pacu_min"].round(), unit="min")
    return s


def fixed_rows(day_cases: pd.DataFrame, preds: pd.DataFrame | None) -> pd.DataFrame:
    f = day_cases[~day_cases["movable"]].copy()
    f["block"], f["seq"] = -1, np.nan
    f["planned_start"], f["planned_end"] = f["enter"], f["exit"]
    if preds is not None:
        p = preds.reindex(f["case_id"].to_numpy())
        f["pred_or_min"] = p["or_q50"].to_numpy()
        f["p_pacu"] = p["p_pacu"].to_numpy()
        f["pred_pacu_min"] = p["pacu_q50"].to_numpy()
    else:
        f["pred_or_min"], f["p_pacu"], f["pred_pacu_min"] = f["book_dur"], np.nan, np.nan
    f["planned_pacu_start"] = f["pacu_start"].where(f["has_pacu"])
    f["planned_pacu_end"] = f["pacu_end"].where(f["has_pacu"])
    return f


def finish(mv: pd.DataFrame, day_cases: pd.DataFrame, preds, policy: str) -> pd.DataFrame:
    out = pd.concat([mv, fixed_rows(day_cases, preds)], ignore_index=True)
    out["policy"] = policy
    return out[COLS].sort_values(["room", "planned_start"]).reset_index(drop=True)


def current_schedule(day, cases: pd.DataFrame | None = None, preds: pd.DataFrame | None = None,
                     params: dict | None = None) -> pd.DataFrame:
    """The day as booked: movable cases in the order they were actually run, planned at
    their booked time (ScheduledDateTime) for book_dur minutes."""
    params = merge_params(params)
    cases = load_cases() if cases is None else cases
    dc = cases[cases["day"] == pd.Timestamp(day)]
    mv = with_blocks(dc[dc["movable"]], params["block_by"])
    mv = mv.sort_values(["room", "enter"])
    mv["seq"] = mv.groupby("room").cumcount()
    mv["planned_start"] = mv["sched"]
    mv["planned_end"] = mv["sched"] + pd.to_timedelta(mv["book_dur"], unit="min")
    if preds is not None:
        p = preds.reindex(mv["case_id"].to_numpy())
        mv["pred_or_min"] = mv["book_dur"].astype(float)
        mv["p_pacu"] = p["p_pacu"].to_numpy()
        q = params["pacu_quantile"] if params["pacu_quantile"] in p.columns else "pacu_q50"
        mv["pred_pacu_min"] = p[q].to_numpy()
        mv["plan_gap"] = float(params["plan_gap"])
        mv = add_pacu_window(mv)
    else:
        mv["pred_or_min"], mv["p_pacu"], mv["pred_pacu_min"] = mv["book_dur"], np.nan, np.nan
        mv["planned_pacu_start"], mv["planned_pacu_end"] = pd.NaT, pd.NaT
    return finish(mv, dc, preds, "current")


def booked_order_schedule(day_cases, preds, params=None, turnover=None, policy="booked_compact"):
    """Booked order, re-timed back to back with predicted durations (reference plan)."""
    params = merge_params(params)
    turnover = turnover or {}
    mv = attach_predictions(with_blocks(day_cases[day_cases["movable"]], params["block_by"]), preds, params, turnover)
    mv["seq"] = mv["booked_seq"]
    blocked = blocked_intervals(day_cases) if params["plan_blocked"] else None
    return finish(compact_times(mv, blocked=blocked), day_cases, preds, policy)


def rule_schedule(day_cases, preds, params=None, turnover=None, longest_first=True, policy="rule"):
    """Within each surgeon block, order cases by expected PACU minutes (p_pacu x median),
    longest first (or shortest first), and run them back to back."""
    params = merge_params(params)
    turnover = turnover or {}
    mv = attach_predictions(with_blocks(day_cases[day_cases["movable"]], params["block_by"]), preds, params, turnover)
    if mv.empty:
        return finish(mv, day_cases, preds, policy)
    mv["exp_pacu"] = mv["p_pacu"] * mv["pacu_q50"].fillna(mv["pred_pacu_min"])
    mv = mv.sort_values(["room", "block", "exp_pacu", "booked_seq"],
                        ascending=[True, True, not longest_first, True])
    mv["seq"] = np.arange(len(mv))
    blocked = blocked_intervals(day_cases) if params["plan_blocked"] else None
    return finish(compact_times(mv, blocked=blocked), day_cases, preds, policy)

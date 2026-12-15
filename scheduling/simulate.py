"""
scheduling/simulate.py  -  Replay a schedule with what actually happened.

Replay rules (identical for every policy, including the current order):
  * Each room runs its movable cases in the schedule's order (`seq`).
  * The room's first case starts at the room's actual first elective entry time (a property
    of the room-day, the same for every policy) or its release time, whichever is later.
  * A later case starts at max(release, previous exit + its realised turnover, surgeon free),
    where release = planned start - early_start minutes and the realised turnover is the gap
    actually observed before that case (clipped to [0, turnover_cap]; the room's planned
    turnover if the case was first in reality).
  * Fixed cases (priority 0-4, add-on room, off-hours) keep their actual room and PACU times;
    their room time is blocked: a movable case only starts if its actual OR time fits before
    the next fixed case in its room (and before the surgeon's next fixed case); otherwise it
    waits until the fixed case has left (+ planned turnover). So no movable case ever overlaps
    a fixed case in its room. (Using the actual duration for this fit check is a simulation
    simplification: the desk is assumed to judge correctly whether a case fits.)
    `conflict_min` (overlap with fixed cases) is therefore 0 and kept only as a check.
  * Each case keeps its actual OR minutes, PACU use, PACU minutes and OR-exit-to-PACU gap
    (clipped to [0, pacu_gap_cap]). Its PACU stay is therefore [exit + gap, + PACU minutes):
    PACU length does not depend on the order (no congestion feedback on discharge delay).
"""

import numpy as np
import pandas as pd

from .schedule import merge_params, tmin

SIM_COLS = ["case_id", "day", "room", "surgeon", "movable", "seq", "planned_start", "sim_start",
            "sim_end", "has_pacu", "sim_pacu_start", "sim_pacu_end", "conflict_min", "policy"]


def actual_result(day_cases: pd.DataFrame, policy: str = "actual") -> pd.DataFrame:
    """What actually happened, in the simulation output format."""
    d = day_cases
    out = pd.DataFrame({
        "case_id": d["case_id"], "day": d["day"], "room": d["room"], "surgeon": d["surgeon"],
        "movable": d["movable"], "seq": np.nan, "planned_start": d["sched"],
        "sim_start": d["enter"], "sim_end": d["exit"], "has_pacu": d["has_pacu"],
        "sim_pacu_start": d["pacu_start"].where(d["has_pacu"]),
        "sim_pacu_end": d["pacu_end"].where(d["has_pacu"]), "conflict_min": 0.0, "policy": policy})
    return out[SIM_COLS].reset_index(drop=True)


def simulate_day(schedule: pd.DataFrame, actuals: pd.DataFrame, params: dict | None = None,
                 turnover: dict | None = None) -> pd.DataFrame:
    """Replay `schedule` (one day) with the actual durations in `actuals` (the day's cases from
    data.load_cases). Returns one row per case with simulated OR and PACU times."""
    P = merge_params(params)
    turnover = turnover or {}
    act = actuals.set_index("case_id")
    policy = schedule["policy"].iloc[0] if len(schedule) else "sim"
    day = pd.Timestamp(act["day"].iloc[0])

    fixed = act[~act["movable"] & act["enter"].notna() & act["or_valid"]]
    f_room, f_surg = {}, {}
    for cid, r in fixed.iterrows():
        a, b = tmin(pd.Series([r["enter"], r["exit"]]), day)
        f_room.setdefault(r["room"], []).append((a, b))
        f_surg.setdefault(r["surgeon"], []).append((a, b))

    mv = schedule[schedule["movable"]].copy()
    if mv.empty:
        return actual_result(actuals, policy)
    a = act.loc[mv["case_id"]]
    mv["or_min"] = a["or_min"].to_numpy()
    mv["turn"] = a["turn_before"].clip(0, P["turnover_cap"]).to_numpy()
    mv["has_pacu"] = a["has_pacu"].to_numpy()
    mv["pacu_min"] = a["pacu_min"].to_numpy()
    mv["gap"] = a["gap_pacu"].clip(0, P["pacu_gap_cap"]).fillna(P["plan_gap"]).to_numpy()
    if P.get("release", "block") == "block":
        # Only the first case of each surgeon block waits for the block's booked start
        # (minus early_start); later cases in a block follow as soon as the room is ready.
        bk = a.groupby([a["room"].to_numpy(), mv["block"].to_numpy()])["sched"].transform("min")
        mv["rel"] = tmin(pd.Series(bk.to_numpy()), day) - P["early_start"]
        mv = mv.sort_values(["room", "seq"])
        first_in_block = mv["block"].ne(mv.groupby("room")["block"].shift())
        mv.loc[~first_in_block, "rel"] = -np.inf
    else:
        mv["rel"] = tmin(mv["planned_start"], day) - P["early_start"]
    room_open = tmin(a.groupby("room")["enter"].min(), day)
    room_open = dict(zip(a.groupby("room")["enter"].min().index, room_open))

    queues = {r: g.sort_values("seq").to_dict("records") for r, g in mv.groupby("room")}
    ptr = {r: 0 for r in queues}
    room_free = {r: None for r in queues}
    surg_free = {}
    res = []

    def candidate(r, c):
        tau = turnover.get(r, 25.0)
        if room_free[r] is None:
            t = max(room_open[r], c["rel"])
        else:
            turn = c["turn"] if np.isfinite(c["turn"]) else tau
            t = max(c["rel"], room_free[r] + turn)
        t = max(t, surg_free.get(c["surgeon"], -np.inf))
        d = c["or_min"]
        moved = True
        while moved:
            moved = False
            for (fa, fb) in f_room.get(r, []):
                if t < fb and t + d > fa:
                    t, moved = fb + tau, True
            for (fa, fb) in f_surg.get(c["surgeon"], []):
                if t < fb and t + d > fa:
                    t, moved = fb, True
        return t

    while True:
        best = None
        for r, q in queues.items():
            if ptr[r] < len(q):
                c = q[ptr[r]]
                t = candidate(r, c)
                if best is None or t < best[2]:
                    best = (r, c, t)
        if best is None:
            break
        r, c, t = best
        ptr[r] += 1
        end = t + c["or_min"]
        room_free[r] = end
        surg_free[c["surgeon"]] = end
        conflict = sum(max(0.0, min(end, fb) - max(t, fa)) for fa, fb in f_room.get(r, []) if fa >= t)
        ps = end + c["gap"] if c["has_pacu"] else np.nan
        pe = ps + c["pacu_min"] if c["has_pacu"] else np.nan
        res.append((c["case_id"], t, end, ps, pe, conflict))

    sim = pd.DataFrame(res, columns=["case_id", "s", "e", "ps", "pe", "conflict_min"])
    out = mv.merge(sim, on="case_id")
    out["sim_start"] = day + pd.to_timedelta(out["s"], unit="min")
    out["sim_end"] = day + pd.to_timedelta(out["e"], unit="min")
    out["sim_pacu_start"] = day + pd.to_timedelta(out["ps"], unit="min")
    out["sim_pacu_end"] = day + pd.to_timedelta(out["pe"], unit="min")
    out["policy"] = policy
    fx = actual_result(actuals[~actuals["movable"]], policy)
    return pd.concat([out[SIM_COLS], fx], ignore_index=True)


def or_metrics(sim: pd.DataFrame, close: str = "15:30") -> dict:
    """Room finish times and overtime of the movable (elective) sessions of one day."""
    mv = sim[sim["movable"]]
    if mv.empty:
        return {}
    day = pd.Timestamp(mv["day"].iloc[0])
    fin = mv.groupby("room")["sim_end"].max()
    fin_h = tmin(fin, day) / 60
    close_h = pd.Timedelta(close + ":00") / pd.Timedelta(hours=1)
    over = np.clip(fin_h - close_h, 0, None) * 60
    return {"rooms": int(len(fin)), "finish_mean_h": float(fin_h.mean()), "finish_max_h": float(fin_h.max()),
            "overtime_min": float(over.sum()), "rooms_overtime": int((over > 0).sum()),
            "conflict_min": float(sim["conflict_min"].sum())}

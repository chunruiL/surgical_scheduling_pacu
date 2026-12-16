"""
scheduling/optimize.py  -  CP-SAT re-sequencing of one day's elective cases to flatten PACU load.

Each movable case keeps its day, room and block: by default a surgeon block (a run of
consecutive cases by one surgeon in the room's booked order); with block_by="service" a
service block (a run of consecutive cases of one SERVICE_CATEGORY, any of its surgeons).
Blocks keep their booked order and never start before their booked start; cases run back to
back with the room's planned turnover. The decision is the order of the cases inside each
block. Formulation in README.md (Full model).

Two equivalent CP-SAT models:
  method="perm" (default)  one Boolean per candidate order of each block (all orders for
                           blocks of <= full_enum_max cases, otherwise a sample of max_perms
                           orders incl. booked and PACU-sorted ones). Load, surgeon use and
                           room finish of every order are precomputed at minute precision, so
                           the model is small and usually solved to optimality.
  method="time_indexed"    x[i,t] = case i starts in slot t. Needed when max_idle > 0 (the
                           plan may then also delay cases, i.e. choose start times).

Planned PACU load of case i, u minutes after planned arrival (end of OR + plan_gap):
  rectangle (pacu_quantile = pacu_q50/q80/q90/mean):  p_pacu_i  for u < that length
  survival  (pacu_quantile = "survival"):             p_pacu_i * S_i(u), S_i log-normal
                                                      fitted to q50/q80/q90
By default the planner sees the scheduled (movable) cases only (background="none"); with
background="profile" it adds the training-period average PACU load of non-scheduled cases by
time of day. Fixed cases' actual room times are blocked in their rooms (plan_blocked).
Objective (per day): w_peak * planned peak + w_sq * sum_t census_t^2 (piecewise linear)
  + w_overtime * minutes past the soft close + w_idle * room finish + w_surgeon * minutes a
  surgeon is planned in two rooms at once.
"""

import itertools
import time

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model
from scipy.stats import norm

from . import config as C
from .schedule import (attach_predictions, blocked_intervals, compact_times, defer, finish,
                       merge_params, tmin, with_blocks)

_BG_CACHE = {}
HORIZON_MIN = 30 * 60


def background_profile(cases: pd.DataFrame, slot: int = 5, start="2029-03-01", end=C.CUTOFF,
                       hours: int = 30) -> np.ndarray:
    """Mean PACU census (beds) of everything except the day's movable electives, per slot
    from 00:00 over `hours`, averaged over training weekdays with electives in [start, end)."""
    key = (slot, start, end, hours, len(cases))
    if key in _BG_CACHE:
        return _BG_CACHE[key]
    from .census import census
    days = cases.loc[cases["movable"] & (cases["day"] >= start) & (cases["day"] < end), "day"].unique()
    st = cases[cases["has_pacu"]]
    t0, t1 = pd.Timestamp(start) - pd.Timedelta(days=2), pd.Timestamp(end) + pd.Timedelta(days=2)
    base = census(st["pacu_start"], st["pacu_end"], t0, t1).astype(float)
    mv = st[st["movable"]]
    acc = np.zeros(hours * 60)
    for d in days:
        i = int((pd.Timestamp(d) - t0) / pd.Timedelta(minutes=1))
        dm = mv[mv["day"] == d]
        mine = census(dm["pacu_start"], dm["pacu_end"], pd.Timestamp(d), pd.Timestamp(d) + pd.Timedelta(hours=hours))
        acc += base[i:i + hours * 60] - mine
    prof = acc / max(1, len(days))
    out = prof[: (hours * 60 // slot) * slot].reshape(-1, slot).mean(axis=1)
    _BG_CACHE[key] = out
    return out


def pacu_shape(row, mode: str, step: int = 1) -> np.ndarray:
    """Planned PACU load (beds) at offsets 0, step, 2*step ... minutes after arrival."""
    p = float(row["p_pacu"])
    if p <= 0.005:
        return np.zeros(0)
    q50 = float(row["pacu_q50"]) if pd.notna(row.get("pacu_q50")) else float(row["pred_pacu_min"])
    if mode == "survival":
        q80, q90 = float(row["pacu_q80"]), float(row["pacu_q90"])
        s80 = (np.log(max(q80, q50 + 1e-6)) - np.log(q50)) / norm.ppf(.8)
        s90 = (np.log(max(q90, q50 + 1e-6)) - np.log(q50)) / norm.ppf(.9)
        sig = float(np.nanmean([s80, s90]))
        if np.isfinite(sig) and sig >= 0.02:
            u = np.arange(0, 2000, step) + step / 2
            s = 1 - norm.cdf((np.log(u) - np.log(q50)) / sig)
            n = int(np.argmax(s < 0.02)) or len(s)
            return p * s[:n]
        length = q50
    else:
        length = float(row["pred_pacu_min"])
    return p * np.ones(max(1, int(round(length / step))))


def _plan_inputs(day_cases, preds, P, turnover):
    mv = attach_predictions(with_blocks(day_cases[day_cases["movable"]], P["block_by"]), preds, P, turnover)
    if mv.empty:
        return mv, {}
    mv = mv.sort_values(["room", "booked_seq"]).reset_index(drop=True)
    day = mv["day"].iloc[0]
    blocked = blocked_intervals(day_cases) if P["plan_blocked"] else {}
    # block windows: block start = max(booked start, previous block's end in booked order).
    # Without blocked time this is order-invariant (cases run back to back).
    mv["rel_min"] = tmin(mv["block_release"], day)
    mv["dur_turn"] = mv["pred_or_min"] + mv["turn_plan"]
    bs = np.zeros(len(mv))
    for room, g in mv.groupby("room", sort=False):
        cursor = None
        for b, gb in g.groupby("block", sort=True):
            s0 = gb["rel_min"].iloc[0] if cursor is None else max(gb["rel_min"].iloc[0], cursor)
            bs[gb.index] = s0
            cursor = s0
            for d, tt in zip(gb["pred_or_min"], gb["turn_plan"]):
                cursor = defer(cursor, d, blocked.get(room, []), tt) + d + tt
    mv["block_start_min"] = bs
    return mv, blocked


def _census_terms(m, terms, bg, P, hint=None, ubs=None):
    """Census variables per slot from {slot: (vars, weights)}; returns peak and sq lists.
    hint: optional {slot: variable part of the census under the hinted (booked) order}, used
    to give CP-SAT a complete feasible starting solution.
    ubs: {slot: upper bound of the variable part} (one order per block / one start per case)."""
    use_bg = P["background"] == "profile" and bg is not None and len(bg)
    cvars, sq, peak_ub, peak_hint = [], [], 0, 0
    for t in sorted(terms):
        b = int(round(100 * bg[t])) if use_bg and 0 <= t < len(bg) else 0
        vs, ws = terms[t]
        ub = b + (ubs.get(t, 0) if ubs is not None else sum(w for w in ws if w > 0))
        c = m.NewIntVar(b, max(b, ub), f"c{t}")
        m.Add(c == b + cp_model.LinearExpr.WeightedSum(vs, ws))
        ch = b + hint.get(t, 0) if hint is not None else None
        if ch is not None:
            m.AddHint(c, ch)
            peak_hint = max(peak_hint, ch)
        cvars.append(c)
        peak_ub = max(peak_ub, ub)
        for lev in range(1, (ub - 1) // 100 + 1):
            u = m.NewIntVar(0, ub - 100 * lev, f"u{t}_{lev}")
            m.Add(u >= c - 100 * lev)
            if ch is not None:
                m.AddHint(u, max(0, ch - 100 * lev))
            sq.append(u)
    peak = m.NewIntVar(0, max(1, peak_ub), "peak")
    if hint is not None:
        m.AddHint(peak, peak_hint)
    for c in cvars:
        m.Add(peak >= c)
    return peak, sq, len(cvars)


def _solve(m, P):
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(P["time_limit"])
    solver.parameters.num_workers = int(P["workers"])
    solver.parameters.random_seed = int(P["seed"])
    st = solver.Solve(m)
    return solver, st


# ---- permutation model ------------------------------------------------------------------------
def _candidate_orders(n, exp_pacu, P, rng):
    if n <= P["full_enum_max"]:
        return np.array(list(itertools.permutations(range(n))), dtype=int)
    base = [tuple(range(n)), tuple(np.argsort(-exp_pacu, kind="stable")), tuple(np.argsort(exp_pacu, kind="stable"))]
    seen = set(base)
    while len(seen) < P["max_perms"]:
        seen.add(tuple(rng.permutation(n)))
    rest = sorted(seen - set(base))
    return np.array(base + rest, dtype=int)


def _sq_part(c):
    """sum over levels k >= 1 of max(0, c - 100 k), c in hundredths of a bed (array)."""
    q = c // 100
    return q * c - 50 * q * (q + 1)


def _coordinate_descent(blocks, base, surg_slots, P, passes=6):
    """Greedy warm start: repeatedly give each block the order that minimises the full
    objective with the other blocks fixed. Returns chosen order index per block."""
    slot = int(P["slot"])
    wp, wq, ws = P["w_peak"], 2 * P["w_sq"], 100 * P["w_surgeon"] / slot
    ks = [0] * len(blocks)
    c = base.astype(np.int64).copy()
    for bl, k in zip(blocks, ks):
        c += bl["load"][k]
    occ = {sg: np.zeros_like(base) for sg in surg_slots}
    for bl, k in zip(blocks, ks):
        for sg, o in (bl["occ"] or {}).items():
            occ[sg] += o[k]

    def surg_pen(o):
        return np.clip(o - slot, 0, None).sum(axis=-1)

    for _ in range(passes):
        improved = False
        for i, bl in enumerate(blocks):
            K = len(bl["load"])
            if K == 1:
                continue
            rest = c - bl["load"][ks[i]]
            cand = rest[None, :] + bl["load"]                       # (K, T)
            obj = wp * cand.max(axis=1) + wq * _sq_part(cand).sum(axis=1) + bl["cost"]
            orest = {sg: occ[sg] - o[ks[i]] for sg, o in (bl["occ"] or {}).items()}
            for sg, o in (bl["occ"] or {}).items():
                obj = obj + ws * surg_pen(orest[sg][None, :] + o)
            k_new = int(np.argmin(obj))
            if obj[k_new] < obj[ks[i]] - 1e-9:
                c = rest + bl["load"][k_new]
                for sg, o in (bl["occ"] or {}).items():
                    occ[sg] = orest[sg] + o[k_new]
                ks[i] = k_new
                improved = True
        if not improved:
            break
    total = (wp * c.max() + wq * _sq_part(c).sum() + sum(bl["cost"][k] for bl, k in zip(blocks, ks))
             + ws * sum(surg_pen(o) for o in occ.values()))
    return ks, float(total)


def _perm_model(mv, P, bg, blocked):
    slot = int(P["slot"])
    close_min = pd.Timedelta(P["close"] + ":00") / pd.Timedelta(minutes=1)
    rng = np.random.default_rng(int(P["seed"]))
    multi_room = set(mv.groupby("surgeon")["room"].nunique().loc[lambda s: s > 1].index)
    last_block = mv.groupby("room")["block"].transform("max")
    n_slots = HORIZON_MIN // slot

    # ---- 1. every candidate order of every block: PACU load, surgeon minutes, room cost ----
    blocks = []
    for (room, b), g in mv.groupby(["room", "block"], sort=True):
        idx = g.index.to_numpy()
        n = len(idx)
        dur = g["pred_or_min"].to_numpy()
        dt = g["dur_turn"].to_numpy()
        gap = g["plan_gap"].to_numpy()
        shapes = [pacu_shape(r, "survival" if P["pacu_quantile"] == "survival" else "rect") for _, r in g.iterrows()]
        exp_pacu = np.array([s.sum() for s in shapes])
        orders = _candidate_orders(n, exp_pacu, P, rng)                  # (K, n) positions -> case
        K = len(orders)
        start = np.empty((K, n))                    # back to back, skipping blocked room time
        cursor = np.full(K, float(g["block_start_min"].iloc[0]))
        tau = float(g["turn_plan"].iloc[0])
        for pos in range(n):
            j = orders[:, pos]
            st = cursor.copy()
            for _ in range(3):
                for a_, b_ in blocked.get(room, []):
                    hit = (st < b_) & (st + dur[j] > a_)
                    st = np.where(hit, b_ + tau, st)
            start[np.arange(K), j] = st
            cursor = st + dt[j]
        load = np.zeros((K, HORIZON_MIN + 2000))
        for j in range(n):
            sh = shapes[j]
            if len(sh) == 0:
                continue
            arr = np.round(start[:, j] + dur[j] + gap[j]).astype(int)
            cols = arr[:, None] + np.arange(len(sh))[None, :]
            np.add.at(load, (np.repeat(np.arange(K), len(sh)), cols.ravel()), np.tile(sh, K))
        load = np.round(100 * load[:, :n_slots * slot].reshape(K, n_slots, slot).mean(axis=2)).astype(np.int64)
        surg = g["surgeon"].to_numpy()
        occ = {}                                    # {surgeon: (K, slots) minutes operating}, surgeons
        for sg in sorted(set(surg) & multi_room):   # who also operate in another room that day
            occm = np.zeros((K, n_slots * slot))
            for j in np.nonzero(surg == sg)[0]:
                s0 = np.round(start[:, j]).astype(int)
                for k in range(K):
                    occm[k, s0[k]:s0[k] + int(round(dur[j]))] = 1
            occ[sg] = occm.reshape(K, n_slots, slot).sum(axis=2).astype(np.int64)
        occ = occ or None
        cost = np.zeros(K)
        if b == last_block.loc[idx[0]]:
            fin = (start + dur[None, :]).max(axis=1)
            cost = 100 * P["w_overtime"] * np.clip(fin - close_min, 0, None) + 100 * P["w_idle"] * fin
            cost = np.round(cost - cost.min())
        blocks.append({"idx": idx, "orders": orders, "load": load, "occ": occ, "cost": cost,
                       "surgeons": sorted(set(surg)), "room": room, "block": b})

    base = np.zeros(n_slots, dtype=np.int64)
    if P["background"] == "profile" and bg is not None and len(bg):
        base[:min(len(bg), n_slots)] = np.round(100 * bg[:n_slots]).astype(np.int64)
    surg_slots = sorted({sg for bl in blocks for sg in (bl["occ"] or {})})

    # ---- 2. greedy warm start (also the fallback if CP-SAT finds nothing in time) ----------
    ks0, cd_obj = _coordinate_descent(blocks, base, surg_slots, P)

    # ---- 3. CP-SAT model, hinted with the warm start -----------------------------------
    m = cp_model.CpModel()
    terms, consts, c_hint, c_ub = {}, np.zeros(n_slots, dtype=np.int64), {}, {}
    surg_terms, s_hint = {}, {}
    cost_terms = []
    for bl, k0 in zip(blocks, ks0):
        K = len(bl["load"])
        y = [m.NewBoolVar(f"y{bl['room']}_{bl['block']}_{k}") for k in range(K)]
        bl["y"] = y
        m.AddExactlyOne(y)
        for k in range(K):
            m.AddHint(y[k], int(k == k0))
        load = bl["load"]
        mn = load.min(axis=0)
        consts += mn
        var = load - mn[None, :]
        for t in np.nonzero(var.any(axis=0))[0]:
            vs, ws = terms.setdefault(int(t), ([], []))
            nzk = np.nonzero(var[:, t])[0]
            vs.extend(y[k] for k in nzk)
            ws.extend(int(var[k, t]) for k in nzk)
            c_hint[int(t)] = c_hint.get(int(t), 0) + int(var[k0, t])
            c_ub[int(t)] = c_ub.get(int(t), 0) + int(var[:, t].max())
        for sg, o in (bl["occ"] or {}).items():
            for t in np.nonzero(o.any(axis=0))[0]:
                key = (sg, int(t))
                s_hint[key] = s_hint.get(key, 0) + int(o[k0, t])
                vs, ws = surg_terms.setdefault(key, ([], []))
                nzk = np.nonzero(o[:, t])[0]
                vs.extend(bl["y"][k] for k in nzk)
                ws.extend(int(o[k, t]) for k in nzk)
        cost_terms += [(y[k], int(bl["cost"][k])) for k in range(K) if bl["cost"][k]]
    # slots with a constant load only still count for the peak
    for t in np.nonzero(consts + base)[0]:
        terms.setdefault(int(t), ([], []))
    bg2 = (base + consts) / 100
    peak, sq, n_c = _census_terms(m, terms, bg2, {**P, "background": "profile"}, hint=c_hint, ubs=c_ub)
    surg_pen = []
    for (sg, t), (vs, ws) in surg_terms.items():
        if sum(ws) <= slot or len(vs) < 2:
            continue
        v = m.NewIntVar(0, sum(ws), f"sv{sg}_{t}")
        m.Add(cp_model.LinearExpr.WeightedSum(vs, ws) <= slot + v)
        m.AddHint(v, max(0, s_hint.get((sg, t), 0) - slot))
        surg_pen.append(v)
    obj = (int(round(P["w_peak"])) * peak + int(round(2 * P["w_sq"])) * sum(sq)
           + int(round(100 * P["w_surgeon"] / slot)) * sum(surg_pen))
    if cost_terms:
        obj += cp_model.LinearExpr.WeightedSum([v for v, _ in cost_terms], [c for _, c in cost_terms])
    m.Minimize(obj)
    solver, st = _solve(m, P)
    ok = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    seq = np.zeros(len(mv))
    for bl, k0 in zip(blocks, ks0):
        k = next((k for k, v in enumerate(bl["y"]) if solver.Value(v)), k0) if ok else k0
        seq[bl["idx"][bl["orders"][k]]] = np.arange(len(bl["idx"]))
    stats = {"status": solver.StatusName(st) if ok else f"{solver.StatusName(st)}_used_warm_start",
             "objective": solver.ObjectiveValue() if ok else cd_obj,
             "bound": solver.BestObjectiveBound() if ok else np.nan,
             "warm_start_objective": cd_obj,
             "planned_peak": solver.Value(peak) / 100 if ok else np.nan,
             "surgeon_overlap_min": int(sum(solver.Value(v) for v in surg_pen)) if ok else np.nan,
             "n_vars": int(sum(len(bl["y"]) for bl in blocks)), "n_census_slots": n_c,
             "blocks_sampled": int(sum(len(bl["idx"]) > P["full_enum_max"] for bl in blocks))}
    return seq, stats


# ---- time-indexed model (allows idle time) ----------------------------------------------------
def _time_indexed_model(mv, P, bg, blocked):
    slot = int(P["slot"])
    day = mv["day"].iloc[0]
    n = len(mv)
    idle = int(round(P["max_idle"] / slot))
    Pi = np.maximum(1, np.round(mv["dur_turn"] / slot)).astype(int)
    Qi = np.maximum(1, np.round(mv["pred_or_min"] / slot)).astype(int)
    Ai = np.round((mv["pred_or_min"] + mv["plan_gap"]) / slot).astype(int)
    lo, hi, hint = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    rel = np.round(mv["rel_min"] / slot).astype(int).to_numpy()
    for room, g in mv.groupby("room", sort=False):
        bl_r = blocked.get(room, [])                       # room time lost to fixed cases (worst case)
        extra = int(np.ceil((sum(b_ - a_ for a_, b_ in bl_r) + (Pi[g.index].max() * slot if bl_r else 0)) / slot)) if bl_r else 0
        cursor = None                                      # block windows in slot units
        for b, gb in g.groupby("block", sort=True):
            idx = gb.index.to_numpy()
            bs = rel[idx[0]] if cursor is None else max(rel[idx[0]], cursor)
            lo[idx] = bs
            hint[idx] = bs + np.concatenate([[0], np.cumsum(Pi[idx])[:-1]])
            cursor = bs + Pi[idx].sum()
            hi[idx] = cursor - Pi[idx] + idle + extra
            if idle or extra:
                cursor += idle + extra
    rooms = mv["room"].to_numpy()

    def allowed(k, t):
        a, b = t * slot, (t + Qi[k]) * slot
        return all(not (a < b_ and b > a_) for a_, b_ in blocked.get(rooms[k], []))
    m = cp_model.CpModel()
    x, s = {}, []
    for k in range(n):
        rng_k = [t for t in range(lo[k], hi[k] + 1) if allowed(k, t)] or [int(hint[k])]
        xs = [m.NewBoolVar(f"x{k}_{t}") for t in rng_k]
        for t, v in zip(rng_k, xs):
            x[k, t] = v
            m.AddHint(v, int(t == hint[k]))
        m.AddExactlyOne(xs)
        sk = m.NewIntVar(int(min(rng_k)), int(max(rng_k)), f"s{k}")
        m.Add(sk == sum(t * x[k, t] for t in rng_k))
        s.append(sk)

    starts = {}
    for (k, t0) in x:
        starts.setdefault(k, []).append(t0)

    def occupancy(ks, dur):
        occ = {}
        for k in ks:
            for t0 in starts[k]:
                for t in range(t0, t0 + dur[k]):
                    occ.setdefault(t, []).append(x[k, t0])
        return occ

    for room, g in mv.groupby("room", sort=False):
        ks = g.index.to_list()
        m.AddNoOverlap([m.NewIntervalVar(s[k], int(Pi[k]), s[k] + int(Pi[k]), f"iv{k}") for k in ks])
        for t, vs in occupancy(ks, Pi).items():
            if len(vs) > 1:
                m.Add(sum(vs) <= 1)
        blocks = [gb.index.to_list() for _, gb in g.groupby("block", sort=True)]
        for b1, b2 in zip(blocks, blocks[1:]):
            for i in b1:
                for j in b2:
                    m.Add(s[j] >= s[i] + int(Pi[i]))
    surg_pen = []
    for sg, g in mv.groupby("surgeon"):
        if g["room"].nunique() < 2:
            continue
        for t, vs in occupancy(g.index.to_list(), Qi).items():
            if len(vs) > 1:
                v = m.NewIntVar(0, len(vs), f"sv{sg}_{t}")
                m.Add(sum(vs) <= 1 + v)
                surg_pen.append(v)
    terms, ubt = {}, {}
    for k, (_, r) in enumerate(mv.iterrows()):
        sh = pacu_shape(r, "survival" if P["pacu_quantile"] == "survival" else "rect", step=slot)
        sh = np.round(100 * sh).astype(int)
        if len(sh):
            for t in range(min(starts[k]) + Ai[k], max(starts[k]) + Ai[k] + len(sh)):
                ubt[t] = ubt.get(t, 0) + int(sh.max())
        for t0 in starts[k]:
            for u, w in enumerate(sh):
                if w:
                    vs, ws = terms.setdefault(t0 + Ai[k] + u, ([], []))
                    vs.append(x[k, t0])
                    ws.append(int(w))
    peak, sq, n_c = _census_terms(m, terms, bg, P, ubs=ubt)
    close_slot = int(round(pd.Timedelta(P["close"] + ":00") / pd.Timedelta(minutes=slot)))
    fin, ot = [], []
    for room, g in mv.groupby("room", sort=False):
        ks = g.index.to_list()
        f = m.NewIntVar(0, int(max(max(starts[k]) + Qi[k] for k in ks)), f"fin_{room}")
        for k in ks:
            m.Add(f >= s[k] + int(Qi[k]))
        o = m.NewIntVar(0, 10_000, f"ot_{room}")
        m.Add(o >= f - close_slot)
        fin.append(f)
        ot.append(o)
    m.Minimize(int(round(P["w_peak"])) * peak + int(round(2 * P["w_sq"])) * sum(sq)
               + int(round(100 * P["w_overtime"] * slot)) * sum(ot)
               + int(round(100 * P["w_idle"] * slot)) * sum(fin)
               + int(round(100 * P["w_surgeon"])) * sum(surg_pen))
    solver, st = _solve(m, P)
    ok = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    start = np.array([solver.Value(v) for v in s]) if ok else hint
    stats = {"status": solver.StatusName(st),
             "objective": solver.ObjectiveValue() if ok else np.nan,
             "bound": solver.BestObjectiveBound() if ok else np.nan,
             "planned_peak": solver.Value(peak) / 100 if ok else np.nan,
             "surgeon_overlap_min": int(sum(solver.Value(v) for v in surg_pen)) * slot if ok else np.nan,
             "n_vars": len(x), "n_census_slots": n_c, "blocks_sampled": 0}
    return start, stats


def optimize_day(day_cases: pd.DataFrame, preds: pd.DataFrame, params: dict | None = None,
                 background: np.ndarray | None = None, turnover: dict | None = None,
                 policy: str = "optimized") -> pd.DataFrame:
    """Re-sequence the day's movable cases (see module docstring).

    day_cases  the day's rows from data.load_cases() (movable and fixed)
    preds      prediction table indexed by case_id (predictions.load_predictions)
    params     overrides of config.DEFAULT_PARAMS
    background planner's expected PACU load of fixed cases per slot (background_profile)
    turnover   planned turnover minutes per room (data.planned_turnover)
    Returns a schedule DataFrame (schedule.COLS); attrs['solve'] holds solver statistics."""
    P = merge_params(params)
    t0 = time.time()
    mv, blocked = _plan_inputs(day_cases, preds, P, turnover or {})
    if mv.empty:
        out = finish(mv, day_cases, preds, policy)
        out.attrs["solve"] = {"status": "no_movable_cases"}
        return out
    if P["max_idle"] > 0 or P["method"] == "time_indexed":
        start, stats = _time_indexed_model(mv, P, background, blocked)
        mv["seq"] = start
        mv["idle_start"] = start * int(P["slot"])
        sched = compact_times(mv, "seq", idle_start="idle_start" if P["max_idle"] > 0 else None,
                              blocked=blocked)
    else:
        seq, stats = _perm_model(mv, P, background, blocked)
        mv["seq"] = mv["block"] * 1000 + seq
        sched = compact_times(mv, "seq", blocked=blocked)
    out = finish(sched, day_cases, preds, policy)
    stats.update(n_cases=len(mv), seconds=round(time.time() - t0, 2))
    ov, bd = stats.get("objective"), stats.get("bound")
    stats["rel_gap"] = (ov - bd) / max(1.0, abs(ov)) if ov is not None and np.isfinite(ov) else np.nan
    out.attrs["solve"] = stats
    return out


def planned_census(schedule: pd.DataFrame, params: dict | None = None, background=None) -> pd.Series:
    """Planned PACU load (beds) of a schedule's movable cases, per minute, plus background."""
    P = merge_params(params)
    s = schedule[schedule["movable"]]
    day = pd.Timestamp(schedule["day"].iloc[0])
    load = np.zeros(HORIZON_MIN + 2000)
    for _, r in s.iterrows():
        if pd.isna(r["planned_pacu_start"]) or pd.isna(r["p_pacu"]):
            continue
        sh = pacu_shape(r, "rect")
        a = int((r["planned_pacu_start"] - day) / pd.Timedelta(minutes=1))
        load[a:a + len(sh)] += sh
    load = load[:HORIZON_MIN]
    if background is not None and P["background"] == "profile":
        load += np.repeat(background, int(P["slot"]))[:HORIZON_MIN]
    return pd.Series(load, index=pd.date_range(day, periods=HORIZON_MIN, freq="min"), name="planned")

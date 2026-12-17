"""
scheduling/config.py  -  Paths, dates and default parameters.

Everything points at the made-up department in demo/ (see demo/make_demo.py). To use other data,
set SCHED_DATA_PATH, SCHED_DERIVED and SCHED_RESULTS to folders outside the repository.
"""

import os
from pathlib import Path


def pacu_time() -> str:
    """Which part of a PACU stay occupies a bed (environment variable PACU_TIME, or
    `evaluate --pacu-time`):
      "stay" (default)  PacuStart -> PacuEnd: the whole stay, discharge delay included.
      "recovery"        PacuStart -> PacuReadyDischarge: the patient leaves when ready
                        (discharge delay left out). Stays with a missing or out-of-order
                        ready time keep their whole stay."""
    v = os.environ.get("PACU_TIME", "stay")
    if v not in ("stay", "recovery"):
        raise ValueError(f"PACU_TIME must be 'stay' or 'recovery', not {v!r}")
    return v


def drop_urgent() -> bool:
    """Environment variable SCHED_DROP_URGENT=1 (or `evaluate --drop-urgent`): urgent cases
    (priority 0-4) are removed from the data entirely, so they neither block rooms or surgeons
    nor occupy PACU beds (a what-if: scheduled cases only)."""
    return os.environ.get("SCHED_DROP_URGENT", "0") in ("1", "true", "yes")


def out_tag() -> str:
    """Suffix of the evaluation output files: SCHED_TAG if set, else '' for stay and
    '_recovery' for recovery, so the default results (read by the app) are never overwritten."""
    return os.environ.get("SCHED_TAG", "" if pacu_time() == "stay" else "_recovery")


PROJ = Path(__file__).resolve().parents[1]
# Environment variables are read once, at import time (set them before importing scheduling)
DATA_PATH = Path(os.environ.get("SCHED_DATA_PATH", PROJ / "demo" / "synthetic_cases.csv"))
DERIVED = Path(os.environ.get("SCHED_DERIVED", PROJ / "demo" / "derived"))
RESULTS = Path(os.environ.get("SCHED_RESULTS", PROJ / "demo" / "results"))

MODEL_PREDICTIONS = DERIVED / "pacu_predictions.csv"           # one forecast per case
BASELINE_PREDICTIONS = DERIVED / "pacu_predictions_baseline.csv"

# Same split as the PACU time predictor (train_and_save.py)
CUTOFF = "2026-03-01"          # training = scheduled before this date
TEST_START = "2026-03-01"
TEST_END = "2026-08-31"        # inclusive

MAX_PACU_MIN = 1440            # PACU stays must be in (0, 1440] minutes
MIN_GROUP = 5                  # baseline: a procedure needs >= 5 training cases

PRED_COLS = ["p_pacu", "pacu_q50", "pacu_q80", "pacu_q90", "pacu_mean", "or_q50", "or_mean"]

# Default parameters for optimisation and replay (see README for meaning)
DEFAULT_PARAMS = {
    # planning grid
    "slot": 5,                   # minutes per time slot
    "pacu_quantile": "survival", # planned PACU load: "survival" (expected occupancy from q50/q80/q90) or a
                                 # rectangle of that length ("pacu_q50", "pacu_q80", "pacu_q90", "pacu_mean")
    "or_col": "or_q50",          # predicted OR minutes column (falls back to book_dur)
    "plan_gap": 2,               # planned minutes from OR exit to PACU arrival
    "block_by": "surgeon",       # what a block is: "surgeon" = a run of consecutive cases by one surgeon in a
                                 # room-day; "service" = a run of consecutive cases of one SERVICE_CATEGORY
                                 # (any surgeons of that service) in a room-day, i.e. the master surgical schedule's
                                 # room-day allocation is kept and cases are re-sequenced within it
    "max_idle": 0,               # minutes of idle time the plan may add to a room (>0 -> time-indexed model)
    "method": "perm",            # "perm" (enumerate block orders) or "time_indexed"
    "full_enum_max": 6,          # blocks with <= this many cases: all orders enumerated
    "max_perms": 1500,           # larger blocks: this many sampled orders (incl. booked and PACU-sorted)
    "close": "15:30",            # nominal room closing time (soft)
    "background": "none",        # PACU load of non-scheduled cases seen by the planner: "none" (default: the
                                 # planner sees scheduled cases only) or "profile" (training-period average by time of day)
    "plan_blocked": True,        # planner keeps rooms free at the fixed (urgent/add-on) cases' actual times
    # objective weights (per bed = 100 demand units)
    "w_peak": 1000.0,            # per bed of planned peak census
    "w_sq": 1.0,                 # convex (squared) census penalty, per bed^2 per slot
    "w_overtime": 20.0,          # per minute past the soft room close
    "w_idle": 2.0,               # per minute of planned idle time in a room
    "w_surgeon": 500.0,          # per slot a surgeon is planned in two rooms at once
    # solver
    "time_limit": 15.0,          # seconds per day
    "workers": 8,
    "seed": 0,
    # replay
    "release": "block",          # replay: "block" = only a surgeon block's first case waits for the block's booked
                                 # start - early_start; "case" = every case waits for its planned start - early_start
    "early_start": 120,          # minutes before the (block) booked start a case may begin
    "turnover_cap": 120,         # realised turnover (gap before a case) is clipped to [0, cap]
    "pacu_gap_cap": 60,          # realised OR exit -> PACU arrival gap is clipped to [0, cap]
}

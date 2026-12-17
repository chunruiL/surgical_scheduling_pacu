# How the optimizer works

For each weekday, the optimizer looks for the order of the planned cases that needs the fewest PACU beds.

- A **block** is one service's run of cases in a room. Only the order inside a block can change.
- Rooms, days, the time each list starts and urgent cases stay as they are.

## What it aims for

It uses forecasts only, and looks for the order with the lowest total penalty:

| Goal | Penalty |
|---|---|
| Low peak of expected PACU patients | 1,000 per bed |
| Steady PACU through the day | 1 per squared patient count, every 5 minutes |
| Rooms finish by 15:30 | 20 per minute late |
| Rooms finish early | 2 per minute |
| No surgeon in two rooms at once | 500 per 5 minutes of overlap |

It is solved with Google OR-Tools (CP-SAT) in a few seconds per day.

## How the orders are compared

Each order is replayed with the surgery and PACU times that happened, under the same rules for every order.
The main assumption is that a patient's PACU time does not depend on the order of the cases.

<details>
<summary>Full model</summary>

Each weekday is solved separately. Time is in minutes; the PACU count uses 5-minute slots.

**Sets.** Rooms r with scheduled cases; in each room the surgeon blocks b = 1..B_r (maximal runs
of consecutive cases by the same surgeon in the booked order); cases J_b; candidate orders
Pi_b of block b (all |J_b|! orders if |J_b| <= 6, else 1,500 orders sampled at random plus the
booked, longest-PACU-first and shortest-PACU-first orders); slots t; surgeons k with cases in
two or more rooms.

**Parameters.**
* d_i predicted OR minutes (`or_q50`; baseline: `book_dur`), tau_r planned turnover (median
  gap between consecutive electives in room r, from the earlier cases),
  g = 2 min planned OR-exit-to-PACU gap.
* rho_b booked start of block b (its earliest ScheduledDateTime). Block start
  S_b = rho_b for the room's first block, S_b = max(rho_b, end of block b-1 in booked order).
* Blocked room time [a_f, e_f) of each fixed case f in the room (actual times).
* For order pi of block b, case start s_i(pi): cases back to back from S_b with gaps tau_r,
  pushed past any blocked interval; planned PACU arrival A_i(pi) = s_i(pi) + d_i + g.
* Planned PACU load of case i, u minutes after arrival: l_i(u) = p_i * 1[u < L_i] with
  L_i = `pacu_q50/q80/q90/mean` ("rectangle"), or l_i(u) = p_i * S_i(u) with S_i the log-normal
  survival curve fitted to q50/q80/q90 ("survival" = expected occupancy). p_i = `p_pacu`.
* lambda_{b,pi,t} = 100 * (mean over the minutes of slot t of sum_i l_i(minute - A_i(pi)))
  (integer, hundredths of a bed); sigma_{b,pi,t} = minutes the block's surgeon operates in slot t;
  phi_{b,pi} = w_ot * max(0, F_r(pi) - 15:30) + w_idle * F_r(pi) for the room's last block
  (F_r = planned finish of the room's last case).
* beta_t = background load seen by the planner: 0 by default (the planner plans the scheduled
  cases on their own); optionally the training-period average load of non-scheduled cases.

**Variables.** y_{b,pi} in {0,1}; census c_t (integer, hundredths of a bed); peak M;
u_{t,k} >= 0; surgeon overlap v_{k,t} >= 0.

**Model.**

    min  w_peak * M  +  2 w_sq * sum_t sum_{k>=1} u_{t,k}  +  sum_b sum_pi phi_{b,pi} y_{b,pi}  +  w_surg * sum v_{k,t}
    s.t. sum_pi y_{b,pi} = 1                                   for every block b
         c_t = beta_t + sum_b sum_pi lambda_{b,pi,t} y_{b,pi}   for every slot t
         M  >= c_t                                              for every slot t
         u_{t,k} >= c_t - 100 k                                 for every slot t, level k = 1, 2, ...
         sum_{b of k} sum_pi sigma_{b,pi,t} y_{b,pi} <= 5 + v_{k,t}   for every multi-room surgeon k, slot t

The u terms are the exact piecewise-linear interpolation of sum_t c_t^2 at integer bed levels
(c^2 = c + 2 sum_{k>=1} max(0, c - k)); sum_t c_t is order-invariant, so this term penalises
within-day census variance. Room no-overlap, turnover, room opening (block release) and
blocked fixed-case time hold by construction of the candidate orders; room closing is soft
(phi); the surgeon constraint is soft with a large weight (a surgeon double-booked across two
rooms by the booked block times cannot always be fixed by re-ordering). Weights (per day):
w_peak = 1000 per bed, w_sq = 1 per bed^2 per slot, w_ot = 20 per overtime minute, w_idle = 2
per minute of room finish, w_surg = 500 per 5-min slot of overlap.

The same problem is also implemented as a time-indexed model (`method="time_indexed"`,
x_{i,t} = case i starts in slot t, room and surgeon capacity per slot, NoOverlap intervals);
it is needed if the plan may insert idle time (`max_idle > 0`, start times become decisions).
It is much slower than the order-enumeration model.

Solved with OR-Tools CP-SAT (a few seconds per day). A greedy
warm start (coordinate descent: give each block, in turn, the order that minimises the full
objective with the other blocks fixed, until nothing improves) is passed to CP-SAT as a
complete hint and is also the fallback if CP-SAT returns no solution in time.

</details>

<details>
<summary>Full replay rules</summary>

Each schedule is built from predictions only, then replayed with what actually happened
(`simulate.py`, identical rules for every policy, including the current order):
* rooms run their scheduled cases in the planned order; the room's first case starts at the
  room's actual first elective entry time (a property of the room-day);
* a later case starts at max(previous exit + its realised turnover, surgeon free); the first
  case of a surgeon block also waits for the block's booked start - 120 min (the surgeon's
  arrival). Realised turnover = the gap observed before that case, clipped to [0, 120] (the
  room's planned turnover if the case was first in reality). Only the order of the plan
  matters, not its predicted clock times, so a plan built with longer predicted durations is
  not penalised by artificial waiting;
* a case only starts if its actual OR time fits before the next fixed case in its room (and
  its surgeon's next fixed case); otherwise it waits until the fixed case has left;
* each case keeps its actual OR minutes, PACU use, PACU minutes and exit-to-PACU gap (clipped
  to [0, 60]);
* census = every actual stay of every non-replayed case (urgent, add-on, off-hours, other
  days: the fixed background) + the replayed stays of the day's scheduled cases.

</details>

<details>
<summary>Files and commands</summary>

```bash
python demo/make_demo.py                   # all results
python -m scheduling.evaluate --help       # one run, with its options
```

| Module | What it does |
|---|---|
| `config.py` | paths, dates and default parameters |
| `data.py` | case file → one row per OR visit |
| `predictions.py` | loads the forecasts; median baseline; perfect-knowledge forecasts |
| `schedule.py`, `optimize.py` | blocks and schedules; the CP-SAT models |
| `simulate.py`, `census.py` | replay; patients in PACU by minute |
| `evaluate.py`, `combine_results.py` | runs the comparison, writes the summaries |
| `app_api.py` | functions the apps use |

</details>

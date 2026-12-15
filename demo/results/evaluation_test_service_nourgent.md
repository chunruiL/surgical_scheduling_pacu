# Policy comparison, test period (126 weekdays with electives)

Realised PACU census after replaying each schedule with actual durations. Urgent cases (priority 0-4) are removed from the data entirely (no room, surgeon or PACU use). Differences are paired by day against `current` (current order replayed in the same simulator).

| policy | mean peak | sd | p95 | max | beds 95% days | beds 100% | within-day var | bed-h/day | min > 8 | min > 10 | overtime min/day | mean room finish |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| actual | 8.37 | 1.54 | 11.0 | 12 | 11 | 12 | 6.96 | 37.3 | 16 | 1.4 | 60 | 14:29 |
| current | 8.35 | 1.55 | 11.0 | 12 | 11 | 12 | 6.90 | 37.3 | 16 | 1.4 | 65 | 14:31 |
| opt_model | 7.56 | 1.24 | 9.8 | 11 | 10 | 11 | 5.61 | 37.3 | 4 | 0.1 | 63 | 14:31 |
| oracle | 6.36 | 0.95 | 8.0 | 8 | 8 | 8 | 4.16 | 37.3 | 0 | 0.0 | 64 | 14:31 |

Paired differences vs `current` (95% bootstrap CI over days):

| policy | d mean peak | CI | days lower / higher | Wilcoxon p | d p95 peak CI | d within-day var | CI | d overtime min/day |
|---|---|---|---|---|---|---|---|---|
| actual | +0.024 | [-0.02, +0.06] | 2% / 4% | 0.257 | [+0.0, +0.0] | +0.063 | [+0.03, +0.11] | -5.7 |
| opt_model | -0.786 | [-0.99, -0.58] | 54% / 11% | 1.97e-10 | [-2.0, +0.0] | -1.293 | [-1.56, -1.04] | -2.3 |
| oracle | -1.992 | [-2.21, -1.77] | 90% / 2% | 9.52e-21 | [-3.8, -2.0] | -2.734 | [-3.02, -2.44] | -1.6 |

Scheduled (re-sequenced) cases' own PACU census, without the fixed background:

| policy | mean peak | sd | p95 | max | beds 95% days | within-day var | d mean peak vs ref | CI | days lower / higher |
|---|---|---|---|---|---|---|---|---|---|
| actual | 8.37 | 1.54 | 11.0 | 12 | 11 | 6.96 | +0.024 | [-0.02, +0.06] | 2% / 4% |
| current | 8.35 | 1.55 | 11.0 | 12 | 11 | 6.90 |  |  |  |
| opt_model | 7.56 | 1.24 | 9.8 | 11 | 10 | 5.61 | -0.786 | [-0.99, -0.58] | 54% / 11% |
| oracle | 6.36 | 0.95 | 8.0 | 8 | 8 | 4.16 | -1.992 | [-2.21, -1.77] | 90% / 2% |

Fixed background (non-scheduled cases + patients carried over from the night before; identical in every policy): 0.0 bed-hours per day vs 37.3 for the scheduled cases; daily background peak 0.00 beds on average; background patients present at the moment of the daily peak 0.00; total peak minus scheduled-only peak 0.00 beds.

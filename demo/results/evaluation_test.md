# Policy comparison, test period (126 weekdays with electives)

Realised PACU census after replaying each schedule with actual durations. Differences are paired by day against `current` (current order replayed in the same simulator).

| policy | mean peak | sd | p95 | max | beds 95% days | beds 100% | within-day var | bed-h/day | min > 8 | min > 10 | overtime min/day | mean room finish |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| actual | 8.51 | 1.57 | 11.0 | 12 | 11 | 12 | 6.90 | 39.2 | 18 | 1.8 | 60 | 14:29 |
| current | 8.46 | 1.55 | 11.0 | 12 | 11 | 12 | 6.79 | 39.2 | 18 | 1.7 | 69 | 14:32 |
| opt_model | 7.90 | 1.32 | 10.0 | 12 | 10 | 12 | 5.74 | 39.2 | 6 | 0.1 | 69 | 14:32 |
| oracle | 6.81 | 1.06 | 8.0 | 10 | 8 | 10 | 4.46 | 39.2 | 0 | 0.0 | 69 | 14:32 |

Paired differences vs `current` (95% bootstrap CI over days):

| policy | d mean peak | CI | days lower / higher | Wilcoxon p | d p95 peak CI | d within-day var | CI | d overtime min/day |
|---|---|---|---|---|---|---|---|---|
| actual | +0.048 | [+0.00, +0.10] | 2% / 7% | 0.0833 | [+0.0, +1.0] | +0.105 | [+0.05, +0.17] | -9.6 |
| opt_model | -0.563 | [-0.75, -0.39] | 48% / 13% | 7.92e-08 | [-2.0, +0.0] | -1.054 | [-1.27, -0.85] | -0.4 |
| oracle | -1.651 | [-1.87, -1.43] | 80% / 2% | 1.63e-18 | [-3.8, -2.0] | -2.335 | [-2.58, -2.09] | +0.2 |

Scheduled (re-sequenced) cases' own PACU census, without the fixed background:

| policy | mean peak | sd | p95 | max | beds 95% days | within-day var | d mean peak vs ref | CI | days lower / higher |
|---|---|---|---|---|---|---|---|---|---|
| actual | 8.37 | 1.54 | 11.0 | 12 | 11 | 6.96 | +0.040 | [-0.01, +0.10] | 2% / 6% |
| current | 8.33 | 1.53 | 11.0 | 12 | 11 | 6.85 |  |  |  |
| opt_model | 7.77 | 1.29 | 10.0 | 11 | 10 | 5.82 | -0.563 | [-0.75, -0.39] | 48% / 14% |
| oracle | 6.67 | 1.02 | 8.0 | 9 | 8 | 4.48 | -1.667 | [-1.89, -1.45] | 81% / 2% |

Fixed background (non-scheduled cases + patients carried over from the night before; identical in every policy): 1.9 bed-hours per day vs 37.3 for the scheduled cases; daily background peak 0.80 beds on average; background patients present at the moment of the daily peak 0.15; total peak minus scheduled-only peak 0.13 beds.

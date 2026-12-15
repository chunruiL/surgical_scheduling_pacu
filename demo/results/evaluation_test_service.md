# Policy comparison, test period (126 weekdays with electives)

Realised PACU census after replaying each schedule with actual durations. Differences are paired by day against `current` (current order replayed in the same simulator).

| policy | mean peak | sd | p95 | max | beds 95% days | beds 100% | within-day var | bed-h/day | min > 8 | min > 10 | overtime min/day | mean room finish |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| actual | 8.51 | 1.57 | 11.0 | 12 | 11 | 12 | 6.90 | 39.2 | 18 | 1.8 | 60 | 14:29 |
| current | 8.46 | 1.55 | 11.0 | 12 | 11 | 12 | 6.79 | 39.2 | 18 | 1.7 | 69 | 14:32 |
| opt_model | 7.71 | 1.21 | 10.0 | 11 | 10 | 11 | 5.53 | 39.2 | 4 | 0.1 | 69 | 14:32 |
| oracle | 6.48 | 0.97 | 8.0 | 8 | 8 | 8 | 4.09 | 39.2 | 0 | 0.0 | 73 | 14:33 |

Paired differences vs `current` (95% bootstrap CI over days):

| policy | d mean peak | CI | days lower / higher | Wilcoxon p | d p95 peak CI | d within-day var | CI | d overtime min/day |
|---|---|---|---|---|---|---|---|---|
| actual | +0.048 | [+0.00, +0.10] | 2% / 7% | 0.0833 | [+0.0, +1.0] | +0.105 | [+0.05, +0.17] | -9.6 |
| opt_model | -0.746 | [-0.96, -0.55] | 52% / 11% | 6.09e-10 | [-2.0, -0.2] | -1.264 | [-1.54, -1.01] | -0.3 |
| oracle | -1.984 | [-2.21, -1.75] | 90% / 2% | 1.49e-20 | [-3.8, -2.0] | -2.702 | [-2.99, -2.41] | +3.8 |

Scheduled (re-sequenced) cases' own PACU census, without the fixed background:

| policy | mean peak | sd | p95 | max | beds 95% days | within-day var | d mean peak vs ref | CI | days lower / higher |
|---|---|---|---|---|---|---|---|---|---|
| actual | 8.37 | 1.54 | 11.0 | 12 | 11 | 6.96 | +0.040 | [-0.01, +0.10] | 2% / 6% |
| current | 8.33 | 1.53 | 11.0 | 12 | 11 | 6.85 |  |  |  |
| opt_model | 7.60 | 1.23 | 9.0 | 11 | 9 | 5.60 | -0.730 | [-0.94, -0.52] | 52% / 13% |
| oracle | 6.34 | 0.96 | 8.0 | 8 | 8 | 4.11 | -1.992 | [-2.21, -1.78] | 91% / 2% |

Fixed background (non-scheduled cases + patients carried over from the night before; identical in every policy): 1.9 bed-hours per day vs 37.3 for the scheduled cases; daily background peak 0.80 beds on average; background patients present at the moment of the daily peak 0.15; total peak minus scheduled-only peak 0.13 beds.

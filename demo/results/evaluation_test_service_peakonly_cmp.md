# Policy comparison, test period (63 weekdays with electives)

Realised PACU census after replaying each schedule with actual durations. Differences are paired by day against `current` (current order replayed in the same simulator).

| policy | mean peak | sd | p95 | max | beds 95% days | beds 100% | within-day var | bed-h/day | min > 8 | min > 10 | overtime min/day | mean room finish |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| actual | 8.60 | 1.68 | 11.0 | 12 | 11 | 12 | 7.12 | 39.9 | 19 | 1.7 | 55 | 14:31 |
| current | 8.51 | 1.65 | 11.0 | 12 | 11 | 12 | 7.02 | 39.9 | 19 | 1.6 | 65 | 14:34 |
| opt_full | 7.84 | 1.25 | 9.9 | 11 | 10 | 11 | 5.76 | 39.9 | 6 | 0.1 | 67 | 14:35 |
| opt_model | 7.83 | 1.30 | 10.0 | 11 | 10 | 11 | 5.77 | 39.9 | 6 | 0.1 | 67 | 14:35 |
| oracle | 6.60 | 0.94 | 8.0 | 8 | 8 | 8 | 4.25 | 39.9 | 0 | 0.0 | 77 | 14:37 |

Paired differences vs `current` (95% bootstrap CI over days):

| policy | d mean peak | CI | days lower / higher | Wilcoxon p | d p95 peak CI | d within-day var | CI | d overtime min/day |
|---|---|---|---|---|---|---|---|---|
| actual | +0.095 | [+0.03, +0.17] | 0% / 10% | 0.0143 | [+0.0, +1.0] | +0.102 | [+0.03, +0.20] | -10.4 |
| opt_full | -0.667 | [-0.97, -0.37] | 51% / 14% | 7.35e-05 | [-2.0, -0.1] | -1.261 | [-1.65, -0.90] | +1.4 |
| opt_model | -0.683 | [-0.98, -0.38] | 52% / 14% | 4.37e-05 | [-2.0, -0.1] | -1.244 | [-1.63, -0.89] | +2.0 |
| oracle | -1.905 | [-2.21, -1.57] | 86% / 2% | 1.15e-10 | [-3.1, -2.0] | -2.766 | [-3.19, -2.33] | +11.8 |

Scheduled (re-sequenced) cases' own PACU census, without the fixed background:

| policy | mean peak | sd | p95 | max | beds 95% days | within-day var | d mean peak vs ref | CI | days lower / higher |
|---|---|---|---|---|---|---|---|---|---|
| actual | 8.40 | 1.69 | 11.0 | 12 | 11 | 7.06 | +0.063 | [-0.00, +0.14] | 2% / 8% |
| current | 8.33 | 1.67 | 11.0 | 12 | 11 | 6.95 |  |  |  |
| opt_full | 7.67 | 1.27 | 9.0 | 11 | 9 | 5.73 | -0.667 | [-0.98, -0.37] | 54% / 19% |
| opt_model | 7.65 | 1.32 | 9.0 | 11 | 9 | 5.75 | -0.683 | [-1.00, -0.37] | 56% / 17% |
| oracle | 6.46 | 0.96 | 8.0 | 8 | 8 | 4.17 | -1.873 | [-2.16, -1.57] | 89% / 0% |

Fixed background (non-scheduled cases + patients carried over from the night before; identical in every policy): 2.0 bed-hours per day vs 37.9 for the scheduled cases; daily background peak 0.81 beds on average; background patients present at the moment of the daily peak 0.21; total peak minus scheduled-only peak 0.21 beds.

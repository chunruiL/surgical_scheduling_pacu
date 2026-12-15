# Policy comparison, test period (63 weekdays with electives)

Realised PACU census after replaying each schedule with actual durations. Differences are paired by day against `current` (current order replayed in the same simulator).

| policy | mean peak | sd | p95 | max | beds 95% days | beds 100% | within-day var | bed-h/day | min > 8 | min > 10 | overtime min/day | mean room finish |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| actual | 8.60 | 1.68 | 11.0 | 12 | 11 | 12 | 7.12 | 39.9 | 19 | 1.7 | 55 | 14:31 |
| current | 8.51 | 1.65 | 11.0 | 12 | 11 | 12 | 7.02 | 39.9 | 19 | 1.6 | 65 | 14:34 |
| opt_actualdur | 7.46 | 1.35 | 9.0 | 12 | 9 | 12 | 5.55 | 39.9 | 5 | 0.4 | 70 | 14:35 |
| opt_actualpacu | 7.11 | 1.14 | 9.0 | 10 | 9 | 10 | 4.56 | 39.9 | 1 | 0.0 | 69 | 14:35 |
| opt_model | 7.84 | 1.25 | 9.9 | 11 | 10 | 11 | 5.76 | 39.9 | 6 | 0.1 | 67 | 14:35 |
| oracle | 6.59 | 0.96 | 8.0 | 8 | 8 | 8 | 4.24 | 39.9 | 0 | 0.0 | 73 | 14:36 |

Paired differences vs `current` (95% bootstrap CI over days):

| policy | d mean peak | CI | days lower / higher | Wilcoxon p | d p95 peak CI | d within-day var | CI | d overtime min/day |
|---|---|---|---|---|---|---|---|---|
| actual | +0.095 | [+0.03, +0.17] | 0% / 10% | 0.0143 | [+0.0, +1.0] | +0.102 | [+0.03, +0.20] | -10.4 |
| opt_actualdur | -1.048 | [-1.40, -0.70] | 60% / 13% | 7.43e-07 | [-2.0, -0.9] | -1.468 | [-1.89, -1.05] | +4.7 |
| opt_actualpacu | -1.397 | [-1.73, -1.08] | 76% / 8% | 4.74e-09 | [-3.0, -1.1] | -2.460 | [-2.88, -2.03] | +4.1 |
| opt_model | -0.667 | [-0.97, -0.37] | 51% / 14% | 7.35e-05 | [-2.0, -0.1] | -1.261 | [-1.65, -0.90] | +1.4 |
| oracle | -1.921 | [-2.24, -1.60] | 87% / 2% | 8.26e-11 | [-3.9, -2.0] | -2.782 | [-3.21, -2.35] | +7.6 |

Scheduled (re-sequenced) cases' own PACU census, without the fixed background:

| policy | mean peak | sd | p95 | max | beds 95% days | within-day var | d mean peak vs ref | CI | days lower / higher |
|---|---|---|---|---|---|---|---|---|---|
| actual | 8.40 | 1.69 | 11.0 | 12 | 11 | 7.06 | +0.063 | [-0.00, +0.14] | 2% / 8% |
| current | 8.33 | 1.67 | 11.0 | 12 | 11 | 6.95 |  |  |  |
| opt_actualdur | 7.29 | 1.31 | 9.0 | 12 | 9 | 5.54 | -1.048 | [-1.40, -0.68] | 56% / 13% |
| opt_actualpacu | 6.95 | 1.07 | 8.9 | 9 | 9 | 4.46 | -1.381 | [-1.71, -1.05] | 75% / 6% |
| opt_model | 7.67 | 1.27 | 9.0 | 11 | 9 | 5.73 | -0.667 | [-0.98, -0.37] | 54% / 19% |
| oracle | 6.44 | 1.00 | 8.0 | 8 | 8 | 4.15 | -1.889 | [-2.19, -1.59] | 90% / 0% |

Fixed background (non-scheduled cases + patients carried over from the night before; identical in every policy): 2.0 bed-hours per day vs 37.9 for the scheduled cases; daily background peak 0.81 beds on average; background patients present at the moment of the daily peak 0.21; total peak minus scheduled-only peak 0.21 beds.

"""PACU-aware OR scheduling: current-practice analysis, CP-SAT re-sequencing, replay evaluation.

Main entry points (see README.md):
    data.load_cases()                         one row per OR visit
    schedule.current_schedule(cases, day)     the day's current schedule
    optimize.optimize_day(day_cases, preds, params)
    simulate.simulate_day(schedule, actuals, params)
    evaluate (CLI)                            python -m scheduling.evaluate --help
"""

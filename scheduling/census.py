"""
scheduling/census.py  -  PACU census (patients in PACU) minute by minute, and daily metrics.

A stay [start, end) occupies a bed in every minute m with start <= m < end.
"""

import numpy as np
import pandas as pd

MIN = np.timedelta64(1, "m")


def _to_min(ts, t0: pd.Timestamp) -> np.ndarray:
    a = pd.to_datetime(pd.Series(ts)).to_numpy("datetime64[ns]")
    return np.floor((a - np.datetime64(t0)) / MIN)


def census(starts, ends, t0, t1) -> np.ndarray:
    """Patients present in each minute of [t0, t1); intervals with NaT are ignored."""
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    n = int((t1 - t0) / pd.Timedelta(minutes=1))
    s, e = _to_min(starts, t0), _to_min(ends, t0)
    ok = ~(np.isnan(s) | np.isnan(e)) & (e > s) & (e > 0) & (s < n)
    s = np.clip(s[ok], 0, n).astype(np.int64)
    e = np.clip(e[ok], 0, n).astype(np.int64)
    d = np.zeros(n + 1, dtype=np.int64)
    np.add.at(d, s, 1)
    np.add.at(d, e, -1)
    return np.cumsum(d[:-1])


def census_series(starts, ends, t0, t1, step: int = 1) -> pd.Series:
    """Census as a Series indexed by timestamp, sampled every `step` minutes (max within step)."""
    c = census(starts, ends, t0, t1)
    idx = pd.date_range(pd.Timestamp(t0), periods=len(c), freq="min")
    s = pd.Series(c, index=idx, name="census")
    if step > 1:
        s = s.resample(f"{step}min").max()
    return s


def day_metrics(c_day: np.ndarray, caps=(10, 12, 14), window=(7 * 60, 21 * 60)) -> dict:
    """Metrics for one day's minute census (length 1440, index 0 = 00:00)."""
    w = c_day[window[0]:window[1]]
    out = {
        "peak": int(c_day.max()),
        "peak_time_h": float(np.argmax(c_day) / 60),
        "bed_hours": float(c_day.sum() / 60),
        "mean_7_21": float(w.mean()),
        "var_7_21": float(w.var()),
        "std_7_21": float(w.std()),
    }
    for cap in caps:
        out[f"min_above_{cap}"] = int((c_day > cap).sum())
        out[f"bedmin_above_{cap}"] = int(np.clip(c_day - cap, 0, None).sum())
    return out


def daily_table(c: np.ndarray, t0, days, **kw) -> pd.DataFrame:
    """day_metrics for each day in `days` from a census array starting at t0."""
    t0 = pd.Timestamp(t0)
    rows = []
    for d in pd.to_datetime(pd.Series(days)):
        i = int((d - t0) / pd.Timedelta(minutes=1))
        rows.append({"day": d, **day_metrics(c[i:i + 1440], **kw)})
    return pd.DataFrame(rows)


def peak_summary(peaks: pd.Series) -> dict:
    """Distribution of daily peak beds and the beds needed to cover 90/95/100% of days."""
    p = pd.Series(peaks).dropna()
    return {
        "days": int(len(p)), "mean": float(p.mean()), "std": float(p.std()),
        "p50": float(p.quantile(.5)), "p90": float(p.quantile(.9)),
        "p95": float(p.quantile(.95)), "max": float(p.max()),
        # smallest bed count B with peak <= B on at least q% of days
        "beds_90pct_days": int(np.quantile(p, .90, method="inverted_cdf")),
        "beds_95pct_days": int(np.quantile(p, .95, method="inverted_cdf")),
        "beds_100pct_days": int(p.max()),
    }

"""
scheduling/combine_results.py  -  Join result files of runs made on the same days into one result
set (days, cases and solve files under a new tag, plus its summary), so the app can compare them.

    python -m scheduling.combine_results            # builds every set in COMBOS

Each set: the days of its first part; the other parts contribute the listed policies on those
days, optionally renamed.
"""

import os

import pandas as pd

from . import config as C

# new tag: [(source tag, policies to take (None = all), {old name: new name})]
COMBOS = {
    # peak + flatness objective (March-May) next to the full objective on the same days
    "_service_peakonly_cmp": [("_service_peakonly", None, {}),
                              ("_service", ["opt_model"], {"opt_model": "opt_full"})],
    # actual OR durations only / actual PACU only, next to both predicted and both actual
    "_service_decomp_all": [("_service_decomp", None, {}),
                            ("_service", ["actual", "opt_model", "oracle"], {})],
}
KINDS = ["days", "cases", "solve"]


def _path(kind, tag, period="test"):
    return C.DERIVED / f"sched_eval_{kind}_{period}{tag}.csv"


def combine(new_tag: str, parts, period="test", verbose=True):
    first_days = None
    for kind in KINDS:
        frames = []
        for src, pols, rename in parts:
            p = _path(kind, src, period)
            if not p.exists():
                continue
            df = pd.read_csv(p, parse_dates=["day"])
            if first_days is None and kind == "days":
                first_days = set(df["day"])
            if pols is not None:
                df = df[df["policy"].isin(pols)]
            df = df[df["day"].isin(first_days)]
            frames.append(df.assign(policy=df["policy"].replace(rename)))
        if frames:
            out = pd.concat(frames, ignore_index=True)
            out.to_csv(_path(kind, new_tag, period), index=False)
            if verbose:
                print(f"{new_tag}: {kind} {len(out):,} rows, policies {sorted(out['policy'].unique())}")
    os.environ["SCHED_TAG"] = new_tag
    from .evaluate import summarize
    summarize(period)


def main():
    for tag, parts in COMBOS.items():
        combine(tag, parts)


if __name__ == "__main__":
    main()

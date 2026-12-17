"""
powerbi/update_data.py  -  Puts the tables of data_demo/ into the Power BI project.

The project (PACU Dashboard.pbip and its two folders) is the one saved by Power BI Desktop. This script
changes two things in it and leaves every other byte alone:
  - the tables packed inside the model (one block of text per table);
  - the week the Schedule page opens on.

    python powerbi/export_tables.py     # writes data_demo/
    python powerbi/update_data.py       # puts it into the project
    python powerbi/check_tables.py      # checks the result
"""

import argparse
import base64
import csv
import re
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "PACU Dashboard"
OPEN_WEEK = "Week of 27 Jul 2026"                                # a typical week, as in dashboard/core.py
LINE = 20000                                                     # characters per line of packed text
PACKED = re.compile(rb'(Demo = Text\.Combine\(\{\r?\n)([ \t]*)"[A-Za-z0-9+/=",\s]*"(\r?\n[ \t]*\}\))')
WEEK = re.compile(rb"'Week of \d{1,2} \w{3} \d{4}'")


def tables(project: Path) -> dict[str, Path]:
    folder = project / f"{NAME}.SemanticModel" / "definition" / "tables"
    return {f.stem: f for f in sorted(folder.glob("*.tmdl"))}


def swap(pattern, replacement, f: Path):
    """Replace the one match of pattern in a file, byte for byte."""
    data = f.read_bytes()
    new, n = pattern.subn(replacement, data)
    if n != 1:
        raise SystemExit(f"{f.name}: expected one place to update, found {n}; nothing written")
    return f, data, new


def pack(raw: bytes, indent: bytes, newline: bytes) -> bytes:
    """A CSV as Power Query text: raw deflate, base64, in lines."""
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    text = base64.b64encode(c.compress(raw) + c.flush())
    return (b"," + newline).join(indent + b'"' + text[i:i + LINE] + b'"' for i in range(0, len(text), LINE))


def unpack(f: Path) -> bytes:
    """The CSV packed inside a table's .tmdl file."""
    block = PACKED.search(f.read_bytes()).group(0)
    return zlib.decompress(base64.b64decode(b"".join(re.findall(rb'"([A-Za-z0-9+/=]+)"', block))), -15)


def main(project: Path = HERE, data: Path = HERE / "data_demo", week: str = OPEN_WEEK):
    with open(data / "ResultSet.csv", encoding="utf-8") as f:
        if not all(r["Data"].startswith("Demo") for r in csv.DictReader(f)):
            raise SystemExit(f"{data} is not marked as made-up data; nothing written")
    with open(data / "Calendar.csv", encoding="utf-8") as f:
        if week not in {r["Week"] for r in csv.DictReader(f)}:
            raise SystemExit(f"{week!r} is not in Calendar.csv; nothing written")
    todo = []
    for name, f in tables(project).items():
        raw = (data / f"{name}.csv").read_bytes()
        todo.append(swap(PACKED, lambda m: m[1] + pack(raw, m[2], b"\r\n" if b"\r\n" in m[1] else b"\n") + m[3], f))
    slicer = project / f"{NAME}.Report" / "definition" / "pages" / "schedule" / "visuals" / "sched_week" / "visual.json"
    todo.append(swap(WEEK, f"'{week}'".encode(), slicer))
    for f, old, new in todo:
        if new != old:
            f.write_bytes(new)
    print(f"{len(todo) - 1} tables and the opening week: {sum(new != old for _, old, new in todo)} files updated")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()

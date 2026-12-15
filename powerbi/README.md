# PACU dashboard in Power BI

The PACU scheduling dashboard (see `dashboard/`) as a Power BI report: the same two pages,
built-in visuals only (no custom visuals), and the same numbers as the Streamlit app.

It shows the trained models applied to made-up cases (see `demo/make_demo.py`).

## What is in this folder

| File or folder | What it is |
|---|---|
| `PACU Dashboard.pbip` | Open this in Power BI Desktop |
| `PACU Dashboard.SemanticModel/` | The data model (TMDL text files): tables, Power Query, relationships, DAX measures |
| `PACU Dashboard.Report/` | The report (PBIR text files): pages, visuals, dark theme |
| `data_demo/` | The tables for the demo: made-up cases, safe to share. A copy is built into the model |
| `export_tables.py` | Writes the tables from the scheduling results |
| `update_data.py` | Puts the tables into the project; changes nothing else in it |
| `check_tables.py` | Checks the project, its tables and the measures' logic before you open Power BI |

## What you need

- **Windows with Power BI Desktop** (free, from the Microsoft Store or microsoft.com).
  Use a 2025 or later version. On an older one, turn on the two preview features
  *Power BI Project (.pbip) save option* and *Store reports using enhanced metadata format (PBIR)*
  under File → Options and settings → Options → Preview features, then restart Desktop.
- **Python** (only to rebuild the tables), with the project's `requirements.txt`.

## First open (demo data)

1. Keep `PACU Dashboard.pbip`, `PACU Dashboard.SemanticModel/` and `PACU Dashboard.Report/` together in
   one folder (any folder), and open `PACU Dashboard.pbip` in Power BI Desktop.
2. Click **Refresh** (Home tab, or the yellow bar). A project opens without data, so every visual is
   empty until this first refresh. The demo tables are built into the model: no file or path is needed.
3. The report should open with the dark theme. If it opens light: **View → Themes → Browse for themes**
   and pick `PACU Dashboard.Report/StaticResources/RegisteredResources/PACU_dark.json`.
4. **File → Save** keeps the loaded data. Power BI Desktop writes it to a local cache
   (`.pbi/cache.abf`), which does not need to be committed.

On the Schedule page, the timelines, the census chart and the case table stay empty until you click a
cell in the calendar.

If tables fail to load, check **Home → Transform data → Edit parameters**: DataFolder must be `demo`
(the default) or the full Windows path of a folder written by `export_tables.py`.

## The two pages

**Schedule.** Pick a week at the top (it opens on the week of 29 July 2030).
- **Cards:** the week's elective blocks, how many our model reorders, and the average and highest
  daily PACU peak, as it happened → with our model.
- **Daily PACU peak chart:** the same for each day.
- **Calendar:** rooms × days. Each cell lists that room-day's service blocks (service, number of
  cases, ↻ if our model changes the order) and is coloured by the first block's service.
- **Click a cell** to see that room and day below:
  - the day's PACU peak, the order of the cases and when the last patient leaves the OR;
  - two timelines of the cases in hours of the day: what happened, and our model's order
    replayed with the same actual durations (blue = in the OR, red = in PACU);
  - all patients in PACU through that day, both ways;
  - the case table: forecasts next to what happened.

  Click the cell again, or an empty area, to clear the choice.

**PACU metrics.** Pick a result set (service blocks, surgeon blocks, urgent cases removed, peak and
flatness objective only, which forecast error matters).
- **Eight headline cards**, as in the Streamlit app.
- **Change in average daily peak** for every schedule; hover for the 95% interval.
- **Beds needed:** the share of days whose peak fits in a given number of beds.
- **Average patients in PACU** by time of day.
- **The gain by how busy the day was.**
- **The month-by-month average peak.**
- **A day-by-day heatmap** of our model's change (green = fewer beds).
- **The full table.**

## Updating the numbers

After rerunning `demo/make_demo.py`:

```bash
python powerbi/export_tables.py
python powerbi/update_data.py
python powerbi/check_tables.py
```

then reopen the project in Power BI Desktop and **Refresh**.

## The data model

Power Query loads each table (built in for the demo, else a CSV from the DataFolder folder) and sets its column types (read with the
"en-US" convention, so decimals parse on any Windows language setting). Nothing else is transformed
there: `export_tables.py` shapes the tables, using the Streamlit dashboard's own functions.

**Lookup tables:**
- `Calendar`: one row per weekday, with week and month.
- `Room` and `Service` (service names and colours).
- `ResultSet`.
- `Schedule`: current practice, our model, hindsight and so on, for each result set.

**Fact tables:**
- `DayResults`: PACU peak, within-day variance and room time past 15:30, per result set × schedule × day.
- `Blocks` and `Cases`: the main result set's calendar and its cases.
- `Census`: patients in PACU through each day.
- `Summary`: the evaluation's averages and 95% intervals.
- `Coverage` and `TimeOfDay`: the beds-needed curve and the time-of-day profile.
- `BusyDays`: the gain by busyness.

**Relationships** run from each lookup table to its fact tables (one-to-many, filters flow from
lookup to facts):
- `ResultSet` → `Schedule` → `DayResults`, `Summary`, `Coverage`, `TimeOfDay`;
- `ResultSet` → `BusyDays`;
- `Calendar` → `DayResults`, `Blocks`, `Cases`, `Census`;
- `Room` → `Blocks`, `Cases`;
- `Service` → `Blocks`.

**DAX measures** (56), grouped in display folders.
- **Results:**
  - `Average daily peak`; `Average peak: current`, `: our model`, `: hindsight`; `Change in average peak: our model`.
  - `Beds for 95% of days`: the smallest peak that covers at least 95% of days, the same rule as the
    Streamlit app. `Beds on the busiest day`.
  - `Days our model lowers the peak`, `Share of hindsight gain`.
  - `Average within-day variance`, `Room minutes past 15:30`.
  - Effect, coverage, time-of-day and busy-day measures.
- **Cards:** the text shown on the cards.
- **Schedule page:**
  - week and day peaks;
  - the calendar's text and colour (`Block label`, `Block colour`);
  - the selected room-day;
  - the case timelines.

Every result measure follows the result set chosen on the metrics page, and uses the main set when
none is chosen. Averages, beds and counts are computed live, so they follow any filter you add (a
month, a weekday). The 95% intervals come precomputed from Python's bootstrap, so they hold for the
whole period only.

## Changing the report

Change it in Power BI Desktop and save. The files are plain text and diff cleanly in git.
`update_data.py` replaces only the packed tables and the opening week, so your changes are kept.

## Known limits

- Built-in visuals only, so it looks plainer than the Streamlit app:
  - the calendar is a matrix of room-days, not bars along the day;
  - the timelines are stacked bars, with the gaps drawn in the panel colour.
- The calendar lists every block in a room-day cell. Clicking a cell shows the whole room-day, not
  one block.
- Clicking a calendar cell also narrows the week cards to that day.

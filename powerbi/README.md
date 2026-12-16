# Power BI dashboard

The scheduling dashboard in Power BI, with the same numbers as the Streamlit version. All cases are made up.

## Open it

You need Windows and Power BI Desktop (2025 or later).

1. Open `PACU Dashboard.pbip`. Keep it next to its two `PACU Dashboard` folders.
2. Click **Refresh**. The pages are empty until you do; the data is built in.
3. On the Schedule page, click a cell in the calendar to see that room and day.

If a table does not load: **Transform data → Edit parameters**, and set `DataFolder` to `demo`.

## The two pages

- **Schedule:** one week of surgeries, what happened and the model's order, with the PACU beds each needs.
- **PACU metrics:** the results over all days, by time of day, month and how busy the day was.

## Update the data

After running `demo/make_demo.py`:

```bash
python powerbi/export_tables.py     # write the tables to data_demo/
python powerbi/update_data.py       # put them into the project
python powerbi/check_tables.py      # check the result
```

Then click **Refresh**. Changes you make to the report in Power BI Desktop are kept.

## How the data is organized

| Tables | Content |
|---|---|
| `Calendar`, `Room`, `Service`, `ResultSet`, `Schedule` | Lists used to filter the others |
| `Blocks`, `Cases`, `Census` | The weekly schedule, its cases, and patients in PACU through the day |
| `DayResults`, `Summary`, `Coverage`, `TimeOfDay`, `BusyDays` | The results |

Averages and bed counts are calculated live, so they follow the filters. The 95% intervals are fixed and cover the
whole period.

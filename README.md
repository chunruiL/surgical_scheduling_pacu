# PACU-Aware OR Scheduling

After surgery, patients recover in the post-anesthesia care unit (PACU), which has a limited number of beds.
This project predicts how long each patient will need a bed, then reorders the day's surgeries so that
fewer beds are needed at the busiest moment.

![Booked cases, then forecast, optimize and replay](docs/images/how_it_works.svg)

Research in the Department of Management Sciences, University of Waterloo. Not for clinical use.

## The idea

When several surgeries end at about the same time, the PACU fills up: patients wait in the operating room (OR)
and the next cases start late. Changing only the **order** of the cases can avoid this.

![The same six cases in two orders: 4 PACU beds in the booked order, 2 in the new order](docs/images/reorder_example.svg)

*A small made-up example. Same cases, same rooms, and each room finishes at the same time: swapping A and C in Room 1 cuts the
beds needed from 4 to 2. Full-size days gain less: in the demo, the average daily peak falls from 8.5 to 7.7 beds.*

**What the model may change:** the order of the planned cases inside a **block** (one surgical service's cases in
one room on one day). **What stays the same:** rooms, days, when each list starts, and urgent cases.

## What is real and what is made up

- **The models are real.** They were trained on past surgical cases from one hospital. They store grouped
  values only, each from at least 10 different patients; no case, patient, surgeon or room is included.
- **The cases and schedules are made up**, set in the year 2030. The results show how the method works, not what a
  real hospital would gain.
- **The model's error scores are real.** They were measured on later cases of the same hospital.

## What is here

| Part | What it does | How to open it |
|---|---|---|
| **PACU time predictor** | Predicts one patient's PACU time | `streamlit run app.py` |
| **Scheduling dashboard** | Compares the booked order with the model's order | `cd dashboard`, then `streamlit run app.py` |
| **Power BI dashboard** | The same scheduling pages in Power BI | Open `powerbi/PACU Dashboard.pbip` (Windows), then **Refresh** |

Install once, with Python 3.11 (on a Mac, also run `brew install libomp`):

```bash
pip install -r requirements.txt
```

### PACU time predictor

Enter what is known when a case is booked; the app predicts the PACU time and compares it with the
procedure's usual time.

![A prediction: 98 minutes in PACU for a same-day knee replacement](docs/images/predictor.png)

### Scheduling dashboard

**The week.** Each bar is a block, coloured by service. ↻ marks a block whose order the model changes.

![The room schedule for one week](docs/images/dashboard_calendar.png)

**One block.** Click a block to compare what happened with the model's order.

![One block in both orders, and the patients in PACU through the day](docs/images/dashboard_block.png)

**The results.** The PACU beds needed over all days, in both orders.

![Headline results and beds needed](docs/images/dashboard_metrics.png)

<details>
<summary>More results: time of day, busy days, month by month, day by day</summary>

![Detailed results](docs/images/dashboard_metrics_detail.png)

</details>

## How it works

1. **Forecast** each case's OR time, its chance of going to the PACU and its PACU time ([`forecast.py`](forecast.py)).
2. **Optimize** the order of the cases for the lowest expected PACU peak and a steady number of patients through the
   day, without pushing rooms into overtime ([`scheduling/README.md`](scheduling/README.md)).
3. **Replay** both orders with what happened to each case, and compare the PACU beds they need. **Hindsight**, the
   best order if everything were known in advance, shows the most that reordering could achieve.

### The main measures

| Measure | Meaning |
|---|---|
| **Daily PACU peak** | Most patients in the PACU at the same time: the beds that day needs |
| **Beds for 95% of days** | Beds that are enough on 95% of days |
| **Within-day variance** | How uneven the PACU is through the day; lower is smoother |
| **Room time past 15:30** | Minutes that rooms run late: the possible cost of a new order |
| **Share of the hindsight gain** | How much of the best possible improvement the model reaches |

### The models

| File | Predicts | Used by |
|---|---|---|
| `models/predictor.pkl` | One patient's PACU time | PACU time predictor |
| `models/forecaster.pkl` | OR time, chance of PACU, PACU time with its range | Scheduling |

**Inputs:** procedure, specialty, patient type, booked time and start, age group, sex and earlier PACU stays.

**Patient protection**, built into [`pipeline.py`](pipeline.py):
- procedures, labels and words seen in fewer than 10 patients are not stored;
- procedure averages are smoothed and rounded, and case counts are not stored;
- surgeons and rooms are not inputs.

## Rebuild the dashboards

```bash
python demo/make_demo.py            # make the cases, forecast, optimize, replay (about 25 minutes)
python powerbi/export_tables.py     # tables for Power BI
python powerbi/update_data.py       # put them into the Power BI project
python powerbi/check_tables.py      # check the result
```

The hospital's cases are not included, so the models cannot be retrained from here. `python train_and_save.py`
runs the same training on the made-up cases instead and writes to `models_demo/`.

## Folders

```
app.py, tabs/                 PACU time predictor
dashboard/                    scheduling dashboard
powerbi/                      Power BI dashboard
pipeline.py, forecast.py      model inputs, forecasts and patient protection
train_and_save.py, models/    training script and trained models
scheduling/                   optimizer and replay
demo/                         made-up cases and results
```

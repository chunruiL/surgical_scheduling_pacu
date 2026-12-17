# PACU-Aware OR Scheduling

After surgery, patients recover in the PACU (post-anesthesia care unit), which has few beds. This project
predicts how long each patient will stay, then reorders the day's surgeries so that fewer beds are needed.

![Booked cases, then forecast, optimize and replay](docs/images/how_it_works.svg)

## The idea

When several surgeries end together, the PACU fills up. Changing only the **order** of the cases can avoid this.

![The same six cases in two orders: 4 PACU beds in the booked order, 2 in the new order](docs/images/reorder_example.svg)

*Made-up example. Over full days in the demo, the average daily peak falls from 8.5 to 7.7 beds.*

## About the data

- **Models:** trained on real cases from one hospital. They store only group values from at least 10 patients each.
- **Cases and schedules shown:** all made up.
- **Model scores in the predictor app:** measured on real cases.

Research project, University of Waterloo. Not for clinical use.

## Run it

With Python 3.11 (on a Mac, first run `brew install libomp`):

```bash
pip install -r requirements.txt
streamlit run app.py                        # PACU time predictor
cd dashboard && streamlit run app.py        # scheduling dashboard
```

Or use [uv](https://docs.astral.sh/uv/), which gets Python 3.11 and the packages for you. For the scheduling dashboard:

```bash
cd dashboard
uv run -p 3.11 --with-requirements ../requirements.txt streamlit run app.py
```

For Power BI (Windows), open `powerbi/PACU Dashboard.pbip` and click **Refresh**.

## PACU time predictor

Before surgery, it estimates how many minutes a patient will stay in the PACU.

- **Inputs:** what is known when the case is booked, such as the procedure (the most important), the patient
  type (for example, same-day or admitted), the booked surgery time and the age group.
- **Model:** the average of three machine-learning models: XGBoost, histogram gradient boosting and random
  forest. Each one learned from past cases and works like a large set of flowcharts: simple yes/no questions,
  such as "Is the surgery booked for more than an hour?", lead to an estimate.

Recovery varies a lot between patients, so treat the estimate as a guide.

## Scheduling optimizer

It looks for an order of the day's surgeries that keeps the PACU from getting crowded. It only changes the order
of one service's cases within their room. Rooms, days, surgeons and urgent cases stay the same.

1. **Predict.** For each case, XGBoost models estimate the surgery time, the chance of needing the PACU and the
   time spent there.
2. **Compare.** It scores many possible orders, for all rooms together because they share one PACU. A good order:
   - has few patients in the PACU at its busiest moment (the main goal)
   - keeps the PACU steady through the day
   - lets the rooms finish on time
   - avoids needing a surgeon in two rooms at once
3. **Choose.** It keeps the best plan it finds in a few seconds, which may not be the perfect one.

The method is called constraint programming, solved with Google's free OR-Tools software.
[Details and formulas](scheduling/README.md)

## Scheduling dashboard

Each bar is one service's cases in a room. ↻ means the model changes their order.

![A 25-second tour: open a block, compare the two orders, then see the overall results](docs/images/dashboard_tour.gif)

<details>
<summary>Screenshots</summary>

![The room schedule for one week](docs/images/dashboard_calendar.png)

![Headline results and beds needed](docs/images/dashboard_metrics.png)

![One block in both orders, and the patients in PACU through the day](docs/images/dashboard_block.png)

![Results by time of day, busy days, month and day](docs/images/dashboard_metrics_detail.png)

</details>

## Learn more

- [The Power BI dashboard](powerbi/README.md)
- [How the made-up cases are created](demo/make_demo.py)

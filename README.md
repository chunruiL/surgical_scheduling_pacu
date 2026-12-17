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
- **Model error scores:** measured on real cases.

Research project, University of Waterloo. Not for clinical use.

## Run it

With Python 3.11 (on a Mac, first run `brew install libomp`):

```bash
pip install -r requirements.txt
streamlit run app.py                        # PACU time predictor
cd dashboard && streamlit run app.py        # scheduling dashboard
```

For Power BI (Windows), open `powerbi/PACU Dashboard.pbip` and click **Refresh**.

## PACU time predictor

![A prediction: 98 minutes in PACU for a same-day knee replacement](docs/images/predictor.png)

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

- [How the optimizer works](scheduling/README.md)
- [The Power BI dashboard](powerbi/README.md)
- [How the made-up cases are created](demo/make_demo.py)

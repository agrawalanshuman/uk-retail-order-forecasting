# Project Guide: From Retail Data to Staffing Decision

This guide follows the project from its source data to its forecast, evaluation, staffing simulation, and demo. It is written for someone who wants to understand what each stage does and where to find it in the repository.

## At a glance

1. Read and clean the historical transaction data.
2. Convert eligible UK invoices into hourly order counts.
3. Build predictors using only calendar information and completed history.
4. Train and compare forecasting models with chronological splits.
5. Calibrate prediction ranges and evaluate on a later 90-day test period.
6. Explain forecast behavior and identify where errors are largest.
7. Simulate staffing choices using forecast demand and explicit cost assumptions.
8. Export results and a fitted model for the interactive demo.
9. Review the results in Gradio or the static backup dashboard.

## 1. Start with the data

The source is UCI's [Online Retail II dataset](https://doi.org/10.24432/C5CG6D), a transaction history from a UK retailer. The notebook looks first for `data/UK_Hourly_Orders.csv`. That checked-in aggregate file lets the notebook run without downloading or processing the original workbook. If it is absent, the notebook retrieves the public UCI workbook and rebuilds the aggregate.

The cleaning step keeps eligible UK purchases, removes cancellations and records without a customer ID, filters invalid products and quantities, and counts each invoice once at its first eligible timestamp. It then groups counts by clock hour, inserts zero-order hours, and removes incomplete dates. The final row for each hour contains a timestamp and its order count.

**Output:** `data/UK_Hourly_Orders.csv`, with 17,688 complete historical clock-hours.

## 2. Build time-safe predictors

For each forecast hour, the notebook creates calendar predictors such as hour, weekday, month, and cyclical encodings. It also calculates lagged counts and daily summaries from earlier completed periods, including the same hour last week and recent daily averages.

The forecast is made at the end of the previous day. Inputs must therefore be known by then. Today's future order counts are never used to build that day's forecast. During the historical replay, each completed test day can become history for later days, while model parameters remain fixed.

The feature list is named `FEATURES` in the notebook. Review that list and the feature construction cells before changing the forecast cutoff or adding predictors.

## 3. Split time in order

The data are divided chronologically so later observations do not leak into training:

- **Training:** historical data up to July 11, 2011. The notebook tunes LightGBM through five expanding time windows within this period.
- **Calibration:** July 12 through September 9, 2011. This separate period is used to estimate prediction ranges.
- **Test:** September 10 through December 8, 2011, containing 90 complete dates and 2,160 hourly forecasts.

The notebook also fits a Ridge regression and evaluates a simple baseline that repeats the same hour from the previous week. The LightGBM model uses the Optuna-selected settings from the chronological validation trials.

## 4. Score forecasts and uncertainty

The notebook compares Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE). Lower values mean better predictions. On the 2,160 test hours, the reported MAEs are 1.133 orders for the previous-week baseline, 1.494 for Ridge, and 0.922 for LightGBM. That is an 18.6% MAE reduction against the baseline.

MAPIE uses the separate calibration period to produce nominal 80% and 90% prediction ranges. Coverage is then measured on the test hours. The nominal 90% range covers 85.7% of test observations overall and 56.1% for the midday block. The lower midday coverage is an operational limitation that warrants manager review.

The notebook also calculates Tree SHAP contributions for example hours. These show which model inputs move a prediction up or down. They describe model behavior and associations, not causes.

## 5. Find weak periods

Forecast errors are grouped by operational shift, weekday, and month. The shift analysis shows the largest error during midday, from noon through 3:59 p.m. The project records a midday MAE of 2.641 orders per hour and average underprediction of 0.919 orders per hour.

Figures such as `visualizations/slices.png`, `visualizations/intervals.png`, and the `Peak.png`, `Quiet.png`, and `Borderline.png` SHAP examples help review these findings. The presentation and decision memo summarize the same evaluation.

## 6. Turn forecasts into staffing scenarios

The simulation focuses on two four-hour shifts, 8 a.m.–noon and noon–4 p.m. For each date, it considers feasible pairs of staffing levels and chooses the lowest forecast-based cost under the selected constraints.

The default assumptions are $72 per picker per shift, capacity of 20 orders per picker, no more than three pickers per shift, a $360 daily wage budget, and a $12 cost per order above capacity. These are scenario assumptions, not observed payroll or service costs. The chosen staffing plan is then assessed against recorded historical orders to count excess demand and simulated cost.

Under the default assumptions, the 90-day simulation reports $1,104 lower cost and 68 fewer excess orders than the previous-week staffing plan. At a $6 excess-order fee, simulated cost is $456 lower but there are 56 more excess orders. These outcomes depend on the assumptions and should be tested against real operating data.

## 7. Save outputs and package the demo

The notebook writes forecast scores, hourly predictions, intervals, staffing rosters, shift summaries, and visualizations under `visualizations/`. It also exports:

- `demo_data/model.txt`, the fitted LightGBM model in its native text format.
- `demo_data/inputs.csv`, the 2,160 test-hour inputs and recorded observations used by the historical replay.

The saved app bundle means the included Gradio demo can run without retraining the model or downloading UCI data.

## 8. Run the interactive Gradio app

Install Python 3.12 and the demo packages listed in `demo-requirements.txt`, then run `python check_demo.py` from the repository root. That check compares predictions, SHAP sums, interval values, roster choices, and cost scenarios with the saved outputs. Start the app with `python app.py` and open [http://127.0.0.1:7860/](http://127.0.0.1:7860/).

The app has two views:

- **Hourly forecast:** select a date, hour, and interval level. Review the point forecast, interval, SHAP drivers, and a what-if adjustment to last week's same-hour count.
- **Staffing simulator:** change wage, worker capacity, budget, or excess-order fee. Review the total 90-day comparison and the selected date's two shifts. Reset restores the defaults.

This is a historical replay, not a live connection to retailer systems. `app.py` binds to `127.0.0.1` and starts without a public sharing link.

## 9. Open the static backup dashboard

Start a local server from the repository root with `python -m http.server 8000 --bind 127.0.0.1`, then open [http://localhost:8000/](http://localhost:8000/). The dashboard reads the saved CSV files and displays hourly results, shift plans, and figures. It does not retrain the model or recalculate staffing after you change assumptions.

Both local addresses work on the computer running the server. To run a temporary hosted Gradio session, open the [notebook in Google Colab](https://colab.research.google.com/github/agrawalanshuman/uk-retail-order-forecasting/blob/main/TeamJam_notebook.ipynb), run all cells, then change `LAUNCH_DEMO` to `True` in its launch cell. The temporary link is available while the Colab runtime remains active.

## Main project files

| File or folder | Purpose |
|---|---|
| `TeamJam_notebook.ipynb` | Data preparation, features, model training, evaluation, explanations, staffing simulation, and app export |
| `data/UK_Hourly_Orders.csv` | Cleaned hourly historical order counts |
| `demo_data/` | Saved model and inputs used by the standalone Gradio replay |
| `app.py` | Interactive forecast and staffing interface |
| `check_demo.py` | Checks the saved app outputs against the published results |
| `visualizations/` | Forecast, interval, roster, score, and explanation outputs |
| `index.html` | Static historical dashboard |
| `TeamJam_memo.pdf` | Short decision memo with results, assumptions, and recommendation |
| `presentation/` | PDF slides and editable PowerPoint deck |

## How to reproduce the full notebook

Create a Python 3.12 environment, install `requirements.txt`, and execute all cells in `TeamJam_notebook.ipynb` from the repository root. The full workflow tunes and fits models, so it takes longer than starting the packaged demo. To reproduce notebook execution in batch, install `nbconvert` as well and use:

```bash
python -m nbconvert --execute --to notebook TeamJam_notebook.ipynb --output executed.ipynb
```

See the [README](README.md) for platform-specific setup commands and the [decision memo](TeamJam_memo.pdf) and [slides](presentation/TeamJam_presentation.pdf) for the concise findings.

# UK retail order forecasting and warehouse staffing

**Team Jam · ISOM 835**  
Anshuman Agrawal, Alizeh Asif and Hoang Phuc Ly (Jerry)

### Project links

- [Read the end-to-end project guide](PROJECT_GUIDE.md) — follow the workflow from source transactions through the forecasts, staffing simulation, and demos.

- [Open the notebook in Google Colab](https://colab.research.google.com/github/agrawalanshuman/uk-retail-order-forecasting/blob/main/TeamJam_notebook.ipynb) — run the model and launch an optional temporary demo.
- [Start the Gradio simulator](#start-the-gradio-simulator) — this link opens the run instructions. After starting it locally, visit <http://127.0.0.1:7860/>.
- [Start the backup dashboard](#start-the-backup-dashboard) — follow the local server instructions, then visit <http://localhost:8000/>.
- [Decision memo](TeamJam_memo.pdf) · [Presentation slides (PDF)](presentation/TeamJam_presentation.pdf) · [Editable presentation (PowerPoint)](presentation/TeamJam_UK_Retail.pptx) · [Notebook file](TeamJam_notebook.ipynb)

**Local links open on the computer running the server.** GitHub displays project files and static images. It does not run the Python simulator. For a hosted demo, open the notebook in Colab and run its demo launch cell while the Colab runtime stays connected.

## The decision

At 11:59 p.m., the UK operations manager needs 24 forecasts for tomorrow. Can we improve on the same hour last week and use those forecasts to assign pickers at 8 a.m. and noon? Our recommendation is to compare both plans for one week while keeping the manager in charge.

| Method | MAE in orders per hour | RMSE |
|---|---:|---:|
| Same hour last week | 1.133 | 2.488 |
| Ridge | 1.494 | 2.393 |
| LightGBM | 0.922 | 1.975 |

LightGBM lowered MAE by **18.6%** across 90 complete days. During the eight hours used for staffing, MAE fell from 2.781 to 2.222. An earlier fixed tree lost to last week in autumn 2010. We would test on current demand before changing schedules.

![Error by operational shift, weekday and month](visualizations/slices.png)

## Forecasting and validation

Daqing Chen, [Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Team Jam transformed 1,067,371 line items into [17,718 aggregate hourly counts](data/UK_Hourly_Orders.csv). The data contain no customer IDs in this export. Count the first qualifying timestamp per UK invoice after excluding cancellations, missing customer IDs, invalid SKUs and negative prices or quantities. The clock follows source timestamps and empty hours count as zero. Invoices approximate warehouse demand. Both partial dates are dropped before modeling.

- The first 28 days supply history. All 26 predictors come from calendar fields or completed days. We assume prompt invoice posting.
- Fit through July 11, 2011. A scikit-learn pipeline encodes Ridge categories. Optuna tunes LightGBM learning rate, leaf count and minimum leaf size across five expanding windows with whole days.
- Calibrate MAPIE on July 12 through September 9. Test September 10 through December 8, 2011. Model weights stay fixed as new history arrives. These dates overlap the milestone analysis.
- The nominal 90% range covered 85.7% overall and 56.1% at midday. Review peak blocks manually. Inspect [ranges](visualizations/intervals.png), [peak](visualizations/Peak.png), [quiet](visualizations/Quiet.png) and [borderline](visualizations/Borderline.png) SHAP examples. The explanations describe model behavior, not causation.

## Staffing scenario

Enumerate the 15 feasible pairs of four-hour shifts. Assume up to three pickers per block, 20 orders per picker, $72 per worker shift, $360 maximum daily wages and $12 per excess order. Compare predicted costs before using actual orders to evaluate the choices.

Across [180 shifts](visualizations/roster.csv), 39 choices changed. Simulated cost fell by $1,104 from $26,532 to $25,428 with 68 fewer excess orders. At $6 per excess order the model saved $456 but produced 56 more excess orders. Payroll, worker capacity and customer delay costs require field measurement.

## Start the Gradio simulator

Use Python 3.12. [Download the project ZIP](https://github.com/agrawalanshuman/uk-retail-order-forecasting/archive/refs/heads/main.zip) and extract it, or clone the repository. Open Terminal (macOS) or PowerShell (Windows) in the project folder containing `app.py`. No model training or UCI download is needed.

**macOS — Terminal**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r demo-requirements.txt
python app.py
```

**Windows — PowerShell**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r demo-requirements.txt
python app.py
```

If PowerShell blocks activation, run `.venv\Scripts\python.exe -m pip install -r demo-requirements.txt` and `.venv\Scripts\python.exe app.py` from the project folder. Keep the terminal open, then click [Open the Gradio simulator](http://127.0.0.1:7860/). Stop it with Ctrl+C. The link works on the computer running the app.

![Gradio simulator forecast and explanation example](visualizations/Peak.png)

**Google Colab** — [open the notebook](https://colab.research.google.com/github/agrawalanshuman/uk-retail-order-forecasting/blob/main/TeamJam_notebook.ipynb) after publication or upload TeamJam_notebook.ipynb directly. Run all cells in a fresh runtime. Section 8 embeds the app code and creates its own files. Set `LAUNCH_DEMO = True` and rerun just that cell. Colab generates a temporary public URL. Anyone with the link can access the demo until it stops or expires. Keep the runtime connected. Turn the toggle off and rerun the cell to close it. Use only this public dataset.

### What to try

1. Open **Staffing simulator** for November 14. Last week suggests one morning picker and LightGBM suggests two. With 37 orders, simulated cost falls from $276 to $144 for that shift.
2. Lower the excess-order cost from $12 to $6. Over 90 days the model saves a simulated $456 but leaves 56 more orders above capacity. Adjust wage, throughput or daily wage limit. Use Reset to recover the original assumptions.
3. Open **Hourly forecast** for November 23 at 12. The live model estimates 16.14 orders and 17 were recorded. Toggle 80% and 90% MAPIE bands. Positive and negative Tree SHAP contributions explain the raw prediction.
4. Change last week’s same-hour observation. The scenario recalculates affected lag, rolling and daily features for the selected hour. The actuals, original intervals and staffing replay stay unchanged. The change is a sensitivity check, not a causal estimate.

The standalone app reads a native LightGBM text model and aggregate hourly features in `demo_data/`. The selected forecast and its contributions are calculated at runtime. Ranges come from the notebook’s frozen MAPIE calibration. Plans are recomputed for all 90 dates. The selected date controls the two-shift detail. Actual counts enter only retrospective scoring. Run `python check_demo.py` to compare the live model and all saved roster decisions. To update the model, rerun the full notebook and restart the app.

## Start the backup dashboard

The dashboard replays supplied results and needs no model packages. Open a second Terminal or PowerShell window in the project folder.

**macOS — Terminal**

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

**Windows — PowerShell**

```powershell
py -3 -m http.server 8000 --bind 127.0.0.1
```

Keep the terminal open, then click [Open the backup dashboard](http://localhost:8000/). Choose a forecast date to view two staffing shifts and 24 hourly forecasts. Stop with Ctrl+C. This link works on the computer running the server.

![Backup dashboard error chart](visualizations/slices.png)

## Reproduce the notebook

**Colab** — open the link above after publication and run all cells in a fresh runtime. If working from an unpublished ZIP, upload the notebook directly to Colab. Without the cached CSV the notebook downloads UCI and reads both Excel sheets. For a faster run upload the included CSV to `/content/data/UK_Hourly_Orders.csv`. Allow several minutes for tuning.

**Local notebook** — install the full requirements below, including Gradio. Use Python 3.12 and a fresh environment. On Windows replace the activation line with `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyter lab TeamJam_notebook.ipynb
```

Run all cells from the repository root. The notebook uses pandas, NumPy, scikit-learn, LightGBM, Optuna, MAPIE, SHAP and Matplotlib. It writes tables and charts to [visualizations](visualizations/). Confirm [scores](visualizations/scores.csv) and the 180-row roster before using updated outputs. Package or platform differences may slightly change results.

AI assistance included Gemini and Codex for coding and interpretation, plus Codex for revision and execution.

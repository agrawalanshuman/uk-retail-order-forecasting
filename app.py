"""Team Jam interactive backtest. Run python app.py from the project root."""
import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
from pathlib import Path
from itertools import product
import gradio as gr
import numpy as np
import pandas as pd
import lightgbm as lgb
from matplotlib.figure import Figure

def change_history(row, delta):
    """Revise the same hour seven days ago and all affected inputs for this hour."""
    x = row.copy()
    lag = "prev_week_baseline"
    d = max(-float(x[lag].iloc[0]), float(delta))
    x[lag] += d
    weeks = x[[lag,"lag_336h","lag_504h","lag_672h"]]
    for stat in ("mean","median","std"):
        x["same_hour_4w_"+stat] = getattr(weeks,stat)(axis=1)
    x["same_hour_7d_mean"] += d/7
    x["same_dow_prev_1w_daily"] += d
    x["same_dow_4w_daily_mean"] += d/4
    for days in (7,14,28):
        x[f"prev_{days}d_daily_mean"] += d/days
    x["prev_day_vs_7d_ratio"] = x.prev_day_total_orders/(x.prev_7d_daily_mean+1)
    x["prev_7d_vs_28d_ratio"] = x.prev_7d_daily_mean/(x.prev_28d_daily_mean+1)
    return x

def allocate(volumes, observed, wage, rate, budget, fee):
    options = sorted((a,b) for a,b in product(range(4),repeat=2) if (a+b)*4*wage<=budget)
    choices = np.array(sorted(options,key=lambda ab:(sum(ab),-ab[1])))
    pay = choices.sum(1)*4*wage
    loss = pay + fee*np.maximum(0,volumes[:,None,:]-choices*4*rate).sum(2)
    team = choices[loss.argmin(1)]
    excess = np.maximum(0,observed-team*4*rate)
    return team,excess,team*4*wage+fee*excess

class Replay:
    def __init__(self, folder="demo_data"):
        self.model = lgb.Booster(model_file=str(Path(folder)/"model.txt"))
        self.data = pd.read_csv(Path(folder)/"inputs.csv",parse_dates=["hour"])
        self.X = self.data[self.model.feature_name()]
        self.days = self.data.hour.dt.strftime("%Y-%m-%d").unique().tolist()
        self.pred = self.predict(self.X)
        assert len(self.days)==90 and len(self.pred)==2160
        assert self.data.hour.diff().dropna().eq(pd.Timedelta(hours=1)).all()

    def predict(self,x):
        return self.model.predict(x,num_threads=2).clip(0)

    def explore(self,day,hour,level,delta):
        h = int(hour)
        start = self.days.index(day)*24
        idx = start+h
        frame = self.data.iloc[start:start+24]
        row = self.X.iloc[[idx]]
        sample = change_history(row,delta)
        base,scenario = self.predict(pd.concat([row,sample]))
        actual = int(frame.order_count.iloc[h])
        prior = int(row.prev_week_baseline.iloc[0])
        changed = int(sample.prev_week_baseline.iloc[0])
        lo,hi = frame["low"+level],frame["high"+level]
        summary = (f"### {day} at {h:02d}:00  ·  {base:.2f} predicted orders\n"
                   f"**{actual} recorded**  ·  {prior} last week  ·  {level}% range **{lo.iloc[h]:.2f} to {hi.iloc[h]:.2f}**")
        if 12<=h<16:
            summary += "\n\n**Midday review required.** The 90% range covered 56.1% of midday hours."
        fig = Figure(figsize=(8,3.3),tight_layout=True)
        ax = fig.subplots()
        t = np.arange(24)
        ax.fill_between(t,lo.to_numpy(),hi.to_numpy(),color="#dbeafe",label=level+"% range")
        ax.plot(t,self.pred[start:start+24],color="#225add",lw=2,label="Forecast")
        ax.scatter(t,frame.order_count,c="#0b8069",s=24,label="Recorded",zorder=3)
        ax.axvline(h,ls=":",color="#b45309")
        ax.set(xlim=(-.4,23.4),ylim=(0,None),xticks=range(0,24,2),xlabel="Hour of day",ylabel="Orders")
        ax.legend(loc="upper left",fontsize=8)
        contrib = self.model.predict(row,pred_contrib=True,num_threads=2)[0]
        assert np.isclose(max(0,contrib.sum()),base)
        top = np.argsort(-abs(contrib[:-1]))[:5]
        drivers = pd.DataFrame({"Feature":[self.X.columns[i] for i in top],
                                "Value":[round(row.iloc[0,i],3) for i in top],
                                "SHAP (orders)":[round(contrib[i],3) for i in top]})
        text = (f"Changing last week's count from **{prior}** to **{changed}** gives **{scenario:.2f} orders** "
                f"({scenario-base:+.2f}). Counts stop at zero. This scenario affects only this preview. "
                "The chart, explanations and staffing replay use the recorded history.")
        return summary,fig,drivers,text

    def plan(self,day,wage,rate,budget,fee):
        def blocks(v):
            return np.asarray(v).reshape(-1,24)[:,8:16].reshape(-1,2,4).sum(2)
        actual = blocks(self.data.order_count)
        i = self.days.index(day)
        tables,totals = [],[]
        for label,v in [("Last week",self.data.prev_week_baseline),("LightGBM",self.pred)]:
            demands = blocks(v)
            team,extra,cost = allocate(demands,actual,wage,rate,budget,fee)
            totals.append([label,int(team.sum()),int(extra.sum()),int(cost.sum())])
            for j,shift in enumerate(["08–12","12–16"]):
                tables.append([label,shift,round(demands[i,j],2),int(actual[i,j]),int(team[i,j]),int(extra[i,j]),int(cost[i,j])])
        diff = totals[1][3]-totals[0][3]
        overflow = totals[1][2]-totals[0][2]
        message = (f"### 90 days  ·  ${abs(diff):,} {'less' if diff<0 else 'more' if diff>0 else 'difference'}"
                   f"  ·  {abs(overflow)} {'fewer' if overflow<0 else 'more' if overflow>0 else 'change in'} excess orders\n"
                   "LightGBM compared with last week. Costs include simulated wages and overflow fees.")
        return (message,pd.DataFrame(totals,columns=["Plan","Worker shifts","Excess orders","Cost ($)"]),
                pd.DataFrame(tables,columns=["Plan","Shift","Forecast","Recorded","Pickers","Excess","Cost ($)"]))

def build_demo(replay):
    with gr.Blocks(title="Team Jam | UK order forecast") as ui:
        gr.Markdown("# Tomorrow’s warehouse shifts\n**TEAM JAM  /  ISOM 835**  ·  Historical replay, September 10 to December 8, 2011. Forecast cutoff 11:59 p.m. the prior evening.")
        date = gr.Dropdown(replay.days,value="2011-11-14",label="Forecast date",allow_custom_value=False)
        with gr.Tab("Hourly forecast"):
            with gr.Row():
                hour = gr.Slider(0,23,9,step=1,label="Hour (24-hour clock)")
                level = gr.Radio(["80","90"],value="90",label="Nominal interval (%)")
            result = gr.Markdown()
            plot = gr.Plot(show_label=False)
            gr.Markdown("### What drove this forecast?\nThe five largest Tree SHAP contributions move the raw forecast up or down from its average. Negative predictions are floored at zero.")
            drivers = gr.Dataframe(interactive=False,show_label=False)
            gr.Markdown("### What if last week had been busier?\nChange the same hour seven days earlier. The model recalculates weekly and daily summaries before predicting again.")
            delta = gr.Slider(-20,20,0,step=1,label="Change in orders last week")
            scenario = gr.Markdown()
        with gr.Tab("Staffing simulator"):
            gr.Markdown("### Choose the planning assumptions\nEach block lasts four hours with up to three dedicated pickers. Both plans minimize predicted cost under the same daily wage limit.")
            with gr.Row():
                wage = gr.Slider(10,40,18,step=1,label="Hourly wage ($)")
                rate = gr.Slider(1,12,5,step=1,label="Orders per picker per hour")
            with gr.Row():
                budget = gr.Slider(0,960,360,step=10,label="Daily wage limit ($)")
                fee = gr.Slider(0,36,12,step=1,label="Cost per excess order ($)")
            reset = gr.Button("Reset staffing assumptions")
            impact = gr.Markdown()
            totals = gr.Dataframe(interactive=False,label="All 90 days")
            schedule = gr.Dataframe(interactive=False,label="Selected day")
            gr.Markdown("Try a $6 fee. Lower simulated cost can come with more unfilled orders. Confirm picking rates and delays before changing the roster.")
        for fn,inputs,outputs in [(replay.explore,[date,hour,level,delta],[result,plot,drivers,scenario]),
                                  (replay.plan,[date,wage,rate,budget,fee],[impact,totals,schedule])]:
            gr.on(triggers=[ui.load]+[x.change for x in inputs],fn=fn,inputs=inputs,outputs=outputs,api_name=fn.__name__,trigger_mode="always_last")
        reset.click(lambda:(18,5,360,12),outputs=[wage,rate,budget,fee])
    return ui

if __name__=="__main__":
    build_demo(Replay()).launch(server_name="127.0.0.1",server_port=7860,share=False)

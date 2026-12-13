"""Run from repository root with python check_demo.py."""
from app import Replay, allocate, change_history, build_demo
import numpy as np
import pandas as pd
r=Replay()
hourly=pd.read_csv('visualizations/hourly.csv')
roster=pd.read_csv('visualizations/roster.csv')
assert np.allclose(r.pred,hourly.pred)
assert np.allclose(r.model.predict(r.X,pred_contrib=True,num_threads=2).sum(axis=1).clip(0),r.pred)
assert np.allclose(r.data.low90,hourly.mapie_lo_90)
assert np.allclose(r.data.high90,hourly.mapie_hi_90)
for pct in (80,90):
    covered=r.data.order_count.between(r.data[f'low{pct}'],r.data[f'high{pct}'])
    print(pct,round(100*covered.mean(),1))
for i,day in enumerate(r.days):
    _,totals,plan=r.plan(day,18,5,360,12)
    for label in ['Last week','LightGBM']:
        x=plan[plan.Plan==label]
        for a,b in [('Pickers','_workers'),('Cost ($)','_cost')]:
            assert np.array_equal(x[a],roster[label+b].iloc[2*i:2*i+2])
    assert np.allclose(change_history(r.X.iloc[[i*24+12]],0),r.X.iloc[[i*24+12]])
for fee,diff,extra in [(6,456,56),(12,1104,-68),(24,2376,-105)]:
    _,t,_=r.plan(r.days[0],18,5,360,fee)
    assert t.iloc[0,3]-t.iloc[1,3]==diff and t.iloc[1,2]-t.iloc[0,2]==extra
for date,h in [(r.days[0],0),("2011-11-23",12),(r.days[-1],23)]:
    print(r.explore(date,h,"80",5)[-1])
assert r.plan(r.days[0],18,5,0,12)[1]['Worker shifts'].sum()==0
ui=build_demo(r)
print('All 2,160 forecasts, SHAP sums, 180 shift pairs and cost scenarios match.')

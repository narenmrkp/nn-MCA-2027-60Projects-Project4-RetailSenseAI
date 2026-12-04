"""RetailSense AI | Author: Narendra Nandyala, Ex-Jr Works Manager (Group-B Gazetted, Ministry of Defence)."""
import os, sys, json, time, shutil, subprocess
from pathlib import Path
if 'google.colab' in sys.modules:
    subprocess.check_call([sys.executable,'-m','pip','-q','install','catboost','lightgbm','xgboost','joblib'])
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from IPython.display import display
import importlib.metadata as md

SEED=42
rng=np.random.default_rng(SEED)
ROOT=Path(os.environ.get('RETAIL_OUTPUT','/content/RetailSense_Project_04' if Path('/content').exists() else '/tmp/RetailSense_Project_04'))
ROOT.mkdir(parents=True,exist_ok=True)
CHARTS=ROOT/'charts'; CHARTS.mkdir(exist_ok=True)
SMOKE=os.environ.get('RETAIL_SMOKE')=='1'
N=300; DAYS=730; H=30; TRAIN=580; VAL=670
DATES=pd.date_range('2024-01-01',periods=DAYS+H)
LAGS=[1,7,14,28]; WINDOWS=[7,14,28]
COLORS=['#7c3aed','#2563eb','#16a34a','#f59e0b','#db2777']
def csv(df,name): df.to_csv(ROOT/(name+'.csv'),index=False)
def js(obj,name): (ROOT/(name+'.json')).write_text(json.dumps(obj,indent=2,default=str,allow_nan=False))
def chart(name):
    plt.tight_layout(); plt.savefig(CHARTS/(name+'.png'),dpi=130,bbox_inches='tight'); plt.show(); plt.close()
def section(s): print('\n'+'='*65+'\n'+s+'\n'+'='*65,flush=True)
section('01 | BUSINESS REQUIREMENTS & MASTER DATA')
req=pd.DataFrame([(f'BR-{i:02}',s) for i,s in enumerate(['30-day SKU-store demand forecast','Temporal model selection','Price and promotion planning','Stockout and excess stock risk','Safety stock and reorder point','Economic order quantity','Budget-constrained replenishment','Explainable AI','Business KPI simulation','Reusable model and reference outputs'],1)],columns=['ID','Requirement']); csv(req,'Business_Requirements')
cats=['Groceries','Beverages','Personal Care','Household','Electronics']
names='Rice,Wheat Flour,Cooking Oil,Sugar,Pulses,Salt,Tea,Coffee,Juice,Soft Drink,Water,Energy Drink,Shampoo,Soap,Toothpaste,Face Wash,Hair Oil,Lotion,Detergent,Floor Cleaner,Dishwash,Tissue,Air Freshener,Handwash,USB Cable,Charger,Earphones,Power Bank,LED Bulb,Mouse'.split(',')
cat=np.repeat(np.arange(5),6); price=rng.uniform(40,450,30); price[cat==4]=rng.uniform(150,1800,6)
products=pd.DataFrame({'product_id':np.arange(1,31),'product_name':names,'category_id':cat,'category':np.array(cats)[cat],'base_price':price.round(2),'unit_cost':(price*rng.uniform(.48,.72,30)).round(2),'base_demand':np.where(cat==4,rng.uniform(5,22,30),rng.uniform(15,65,30)),'lead_time':rng.integers(3,11,30),'elasticity':rng.uniform(.8,2.2,30)})
stores=pd.DataFrame({'store_id':np.arange(1,11),'city':'Hyderabad Bengaluru Chennai Mumbai Delhi Pune Visakhapatnam Vijayawada Kolkata Kochi'.split(),'store_factor':rng.uniform(.75,1.4,10)})
panel=stores.merge(products,how='cross'); panel['series_id']=np.arange(N); panel['local_factor']=rng.uniform(.8,1.2,N)
csv(products,'Product_Master'); csv(stores,'Store_Master'); csv(panel,'Store_Product_Master')
section('02 | SYNTHETIC DEMAND & KNOWN FUTURE PROMOTIONS')
day=np.repeat(np.arange(DAYS+H),N); sid=np.tile(np.arange(N),DAYS+H); dates=DATES[day]
schedule=pd.DataFrame({'day_index':day,'series_id':sid,'date':dates})
for c in ['store_id','product_id','category_id','base_price','unit_cost','lead_time']: schedule[c]=panel[c].to_numpy()[sid]
schedule['dow']=dates.dayofweek; schedule['month']=dates.month; schedule['weekend']=(dates.dayofweek>=5).astype(int)
schedule['holiday']=np.array([(d.month,d.day) in {(1,1),(1,14),(1,26),(8,15),(10,2),(12,25)} for d in DATES],dtype=int)[day]
schedule['annual_sin']=np.sin(2*np.pi*day/365.25); schedule['annual_cos']=np.cos(2*np.pi*day/365.25)
schedule['promotion']=(rng.random(len(day))<np.where(schedule.weekend,.20,.09)).astype(int)
schedule['discount']=schedule.promotion*rng.uniform(.05,.25,len(day)); schedule['selling_price']=(schedule.base_price*(1-schedule.discount)).round(2); schedule['price_ratio']=schedule.selling_price/schedule.base_price
Y=np.empty((DAYS,N),dtype=np.float32); shock=np.zeros(N)
base=(panel.base_demand*panel.store_factor*panel.local_factor).to_numpy(); category=panel.category_id.to_numpy()
for d in range(DAYS):
    f=schedule.iloc[d*N:(d+1)*N]; shock=.65*shock+rng.normal(0,.10,N)
    season=np.where((category==1)&(DATES[d].month in [3,4,5,6]),1.3,1.)*np.where((category==4)&(DATES[d].month in [10,11,12]),1.35,1.)
    mu=base*(1+.18*np.sin(2*np.pi*d/365.25))*(1+.00035*d)*(1+.18*f.weekend.to_numpy())*(1+.30*f.holiday.to_numpy())*(1+.12*f.promotion.to_numpy())*f.price_ratio.to_numpy()**(-panel.elasticity.to_numpy())*season*np.exp(shock)
    Y[d]=rng.poisson(mu)
retail=schedule.iloc[:DAYS*N].copy(); retail['demand_units']=Y.ravel().astype(int); retail['potential_revenue']=retail.demand_units*retail.selling_price
assert len(retail)==219000 and not retail.duplicated(['date','series_id']).any() and not retail.isna().any().any()
csv(retail,'Retail_Demand_Dataset'); csv(schedule.iloc[DAYS*N:],'Future_Price_Promotion_Schedule')
section('03 | EDA')
for key,label in [('date','Daily_Demand'),('category_id','Category_Demand'),('store_id','Store_Demand'),('dow','Weekly_Demand'),('promotion','Promotion_Demand')]:
    a=retail.groupby(key).demand_units.agg(['sum','mean','count']).reset_index(); csv(a,label)
    plt.figure(figsize=(11,4)); x=a[key]; y=a['sum'] if key in ['date','category_id','store_id'] else a['mean']
    if key=='date': plt.plot(x,y,color=COLORS[0]); plt.plot(x,y.rolling(30).mean(),color=COLORS[3])
    else: plt.bar(x.astype(str),y,color=COLORS[0])
    plt.title(label.replace('_',' ')); plt.ylabel('Demand units'); chart(label)
section('04 | LEAKAGE-FREE FEATURES & TRAINING')
BASE=['store_id','product_id','category_id','day_index','dow','month','weekend','holiday','annual_sin','annual_cos','promotion','discount','selling_price','price_ratio']
FEATURES=BASE+[f'lag_{l}' for l in LAGS]+[f'{s}_{w}' for w in WINDOWS for s in ['mean','std']]
def make_features(frame,history):
    frame=frame.sort_values('series_id'); history=np.asarray(history,dtype=np.float32)
    assert len(history)>=28 and history.shape[1]==len(frame)
    x=frame[BASE].copy()
    for l in LAGS: x[f'lag_{l}']=history[-l]
    for w in WINDOWS: x[f'mean_{w}']=history[-w:].mean(axis=0); x[f'std_{w}']=history[-w:].std(axis=0)
    return x[FEATURES].astype('float32')
X=pd.concat([make_features(schedule.iloc[d*N:(d+1)*N],Y[d-28:d]) for d in range(28,TRAIN)],ignore_index=True); target=Y[28:TRAIN].ravel()
assert len(X)==165600 and np.isfinite(X.to_numpy()).all()
csv(pd.DataFrame([['Training',0,580,174000],['Usable training',28,580,165600],['Validation',580,670,27000],['Test',670,730,18000]],columns=['Split','Start_day_inclusive','End_day_exclusive','Records']),'Temporal_Split_Summary')
it=3 if SMOKE else 350
models={'CatBoost':CatBoostRegressor(iterations=it,depth=7,learning_rate=.07,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False),'LightGBM':LGBMRegressor(n_estimators=it,learning_rate=.06,num_leaves=31,n_jobs=2,verbosity=-1,random_state=42),'XGBoost':XGBRegressor(n_estimators=it,max_depth=6,learning_rate=.07,tree_method='hist',n_jobs=2,random_state=42)}
times={}
for name,m in models.items():
    t=time.perf_counter(); m.fit(X,target); times[name]=time.perf_counter()-t; print(name,round(times[name],2),'seconds',flush=True)
METHODS=['Seasonal Naive','Moving Average']+list(models)
def recursive_forecast(name,history,plan,model=None):
    hist=np.asarray(history,dtype=np.float32).copy(); out=[]
    for d,f in plan.groupby('day_index',sort=True):
        f=f.sort_values('series_id'); assert np.array_equal(f.series_id.to_numpy(),np.arange(hist.shape[1]))
        if name=='Seasonal Naive': p=hist[-7]
        elif name=='Moving Average': p=hist[-7:].mean(axis=0)
        else: p=model.predict(make_features(f,hist))
        p=np.maximum(np.asarray(p,dtype=np.float32),0); assert np.isfinite(p).all()
        r=f[['date','day_index','series_id','store_id','product_id','selling_price','unit_cost','lead_time','promotion']].copy(); r['forecast_units']=p; out.append(r); hist=np.vstack([hist[-27:],p])
    return pd.concat(out,ignore_index=True)
def metrics(a,p):
    a=np.asarray(a,dtype=float); p=np.asarray(p,dtype=float); e=p-a; den=np.abs(a)+np.abs(p)
    return dict(MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),WAPE_pct=float(100*np.abs(e).sum()/max(a.sum(),1e-9)),SMAPE_pct=float(100*np.divide(2*np.abs(e),den,out=np.zeros_like(e),where=den>0).mean()),R2=float(r2_score(a,p)),Bias_pct=float(100*e.sum()/max(a.sum(),1e-9)))
def evaluate(start,end):
    rows=[]; outputs=[]
    for name in METHODS:
        blocks=[]
        for origin in range(start,end,H):
            f=recursive_forecast(name,Y[origin-28:origin],schedule.iloc[origin*N:min(origin+H,end)*N],models.get(name)); f['actual_units']=Y[f.day_index.to_numpy(),f.series_id.to_numpy()]; f['origin']=origin; f['horizon_day']=f.day_index-origin+1; f['model']=name; blocks.append(f)
        z=pd.concat(blocks,ignore_index=True); outputs.append(z); rows.append({'Model':name,**metrics(z.actual_units,z.forecast_units),'Training_seconds':times.get(name,0.)}); print(name,round(rows[-1]['WAPE_pct'],3),flush=True)
    return pd.DataFrame(rows).sort_values('WAPE_pct').reset_index(drop=True),pd.concat(outputs,ignore_index=True)
section('05 | VALIDATION: THREE 30-DAY ORIGINS')
vm,vp=evaluate(TRAIN,VAL); best=str(vm.iloc[0].Model); csv(vm,'Validation_Model_Comparison'); csv(vp,'Validation_Forecast_Results'); display(vm)
section('06 | INDEPENDENT TEST: TWO 30-DAY ORIGINS')
tm,tp=evaluate(VAL,DAYS); csv(tm,'Independent_Test_Model_Comparison'); csv(tp,'Independent_Test_Forecasts'); display(tm); print('Selected on validation:',best)
selected=tp[tp.model==best]; val_selected=vp[vp.model==best]; future=schedule.iloc[DAYS*N:].copy(); forecast=recursive_forecast(best,Y[-28:],future,models.get(best)); csv(forecast,'Future_30_Day_Forecast')
plt.figure(figsize=(11,4)); x=np.arange(len(vm)); plt.bar(x-.18,vm.WAPE_pct,.36,label='Validation',color=COLORS[0]); plt.bar(x+.18,tm.set_index('Model').loc[vm.Model,'WAPE_pct'],.36,label='Test',color=COLORS[3]); plt.xticks(x,vm.Model,rotation=15); plt.ylabel('WAPE %'); plt.legend(); chart('Model_Comparison')
a=selected.groupby('date')[['actual_units','forecast_units']].sum(); plt.figure(figsize=(12,4)); plt.plot(a.index,a.actual_units,label='Actual'); plt.plot(a.index,a.forecast_units,label='Forecast'); plt.legend(); chart('Holdout_Actual_vs_Forecast')
a=forecast.groupby('date').forecast_units.sum(); plt.figure(figsize=(12,4)); plt.plot(a.index,a,color=COLORS[0]); plt.title('Next 30 days network forecast'); chart('Future_Forecast')
csv(selected.groupby('horizon_day').apply(lambda g: pd.Series(metrics(g.actual_units,g.forecast_units))).reset_index(),'Horizon_Metrics')
section('07 | EXPLAINABLE AI')
# CatBoost native TreeSHAP avoids external SHAP version conflicts.
# For other selected tree models use their native contribution APIs.
xx=make_features(future.iloc[:N],Y[-28:]); sample=xx.iloc[:100]; explanation_model=best
if best not in models: explanation_model='CatBoost'
m=models[explanation_model]
if explanation_model=='CatBoost': contributions=m.get_feature_importance(Pool(sample),type='ShapValues')
elif explanation_model=='LightGBM': contributions=m.booster_.predict(sample,pred_contrib=True)
else:
    import xgboost as xgb
    contributions=m.get_booster().predict(xgb.DMatrix(sample),pred_contribs=True)
contributions=np.asarray(contributions); assert np.allclose(contributions.sum(axis=1),m.predict(sample),rtol=1e-4,atol=1e-3)
importance=pd.DataFrame({'Feature':FEATURES,'Mean_Absolute_SHAP':np.abs(contributions[:,:-1]).mean(axis=0)}).sort_values('Mean_Absolute_SHAP',ascending=False); csv(importance,'Global_SHAP_Importance')
local=pd.DataFrame({'Feature':FEATURES,'Value':sample.iloc[0].to_numpy(),'SHAP':contributions[0,:-1]}); csv(local,'Local_SHAP_Explanation'); js({'explained_model':explanation_model,'selected_model':best,'sample_count':len(sample),'base_value':float(contributions[0,-1]),'raw_prediction':float(m.predict(sample.iloc[:1])[0]),'note':'First-day forecast features; SHAP explains raw model, not causal effects. If baseline wins, SHAP explains CatBoost comparator.'},'SHAP_Metadata')
plt.figure(figsize=(9,6)); a=importance.head(12).iloc[::-1]; plt.barh(a.Feature,a.Mean_Absolute_SHAP,color=COLORS[0]); plt.title('TreeSHAP — '+explanation_model); chart('SHAP_Importance')
section('08 | INVENTORY INTELLIGENCE & BUDGET SIMULATION')
# Validation forecast residuals only; estimate lead-time error from contiguous windows within origins.
# Scenario: no outstanding orders/backorders, one order arrives after fixed lead time.
BUDGET=1_000_000; SERVICE=.95; ORDER_COST=500; HOLDING=.22
inv=panel[['series_id','store_id','product_id','product_name','category','city','unit_cost','base_price','lead_time']].copy(); inv['forecast_daily']=forecast.groupby('series_id').forecast_units.mean().reindex(inv.series_id).to_numpy(); inv['on_hand']=np.floor(inv.forecast_daily*rng.uniform(1,16,N)).astype(int); inv['inventory_position']=inv.on_hand
rows=[]
for r in inv.itertuples(index=False):
    f=forecast[forecast.series_id==r.series_id].sort_values('day_index'); p=f.forecast_units.to_numpy(); L=int(r.lead_time)
    v=val_selected[val_selected.series_id==r.series_id].copy(); v['err']=v.actual_units-v.forecast_units
    errors=np.concatenate([g.sort_values('horizon_day').err.rolling(L).sum().dropna().to_numpy() for _,g in v.groupby('origin')]); sigma=max(float(errors.std()),1e-6); mu=float(errors.mean()); lead=float(p[:L].sum()); ss=max(0.,mu+norm.ppf(SERVICE)*sigma); rop=lead+ss
    eoq=np.sqrt(2*max(r.forecast_daily,0)*365*ORDER_COST/(HOLDING*r.unit_cost)); need=int(np.ceil(max(0.,rop-r.inventory_position))); qty=int(np.ceil(max(need,eoq))) if need>0 else 0
    risk=float(norm.sf((r.inventory_position-lead-mu)/sigma)); rows.append({'series_id':r.series_id,'lead_demand':lead,'lead_error_mean':mu,'lead_error_std':sigma,'safety_stock':ss,'reorder_point':rop,'EOQ':eoq,'stockout_probability':risk,'recommended_qty':qty,'coverage_days':r.on_hand/max(r.forecast_daily,1e-6),'overstock_flag':bool(r.on_hand>p.sum()),'priority_score':risk*max(r.base_price-r.unit_cost,0)/r.unit_cost})
inv=inv.merge(pd.DataFrame(rows),on='series_id'); inv['allocated_qty']=0; remaining=BUDGET
for i in inv.sort_values('priority_score',ascending=False).index:
    cost=float(inv.at[i,'unit_cost']); q=min(int(inv.at[i,'recommended_qty']),int(remaining//cost)); inv.at[i,'allocated_qty']=q; remaining-=q*cost
inv['purchase_cost']=inv.allocated_qty*inv.unit_cost; assert inv.purchase_cost.sum()<=BUDGET+1e-6
# Compare no replenishment vs one budgeted order, on identical deterministic forecast demand.
# Lost sales, not backorders; arrival before demand on day L+1.
scenarios=[]
for r in inv.itertuples(index=False):
    f=forecast[forecast.series_id==r.series_id].sort_values('day_index'); p=f.forecast_units.to_numpy(); prices=f.selling_price.to_numpy()
    for label,q in [('No replenishment',0),('Budgeted replenishment',r.allocated_qty)]:
        stock=float(r.on_hand); sold=lost=revenue=margin=holding=0.
        for d,(demand,price) in enumerate(zip(p,prices)):
            if d==r.lead_time: stock+=q
            s=min(stock,float(demand)); stock-=s; sold+=s; lost+=demand-s; revenue+=s*price; margin+=s*(price-r.unit_cost); holding+=stock*r.unit_cost*HOLDING/365
        scenarios.append({'series_id':r.series_id,'scenario':label,'sold_units':sold,'lost_units':lost,'revenue':revenue,'gross_margin':margin,'holding_cost':holding,'ordering_cost':ORDER_COST if q else 0.,'ending_inventory':stock,'purchase_cost':q*r.unit_cost})
sim=pd.DataFrame(scenarios); k=sim.groupby('scenario').sum(numeric_only=True).drop(columns='series_id'); k['net_contribution']=k.gross_margin-k.holding_cost-k.ordering_cost; k['fill_rate_pct']=100*k.sold_units/(k.sold_units+k.lost_units); csv(sim,'Inventory_Simulation_Detail'); csv(k.reset_index(),'Business_Scenario_Comparison'); csv(inv,'Inventory_Optimization_Report'); display(k.round(2)); display(inv.sort_values('stockout_probability',ascending=False).head(10))
plt.figure(figsize=(8,4)); plt.bar(k.index,k.fill_rate_pct,color=COLORS[:2]); plt.ylabel('Simulated fill rate %'); chart('Inventory_Fill_Rate')
plt.figure(figsize=(8,4)); plt.bar(k.index,k.net_contribution,color=COLORS[:2]); plt.ylabel('INR'); chart('Business_Contribution')
summary={'selected_model':best,'records':len(retail),'series':N,'forecast_days':H,'validation':vm.iloc[0].to_dict(),'test':tm[tm.Model==best].iloc[0].to_dict(),'purchase_budget':BUDGET,'allocated_budget':float(inv.purchase_cost.sum()),'unused_budget':float(BUDGET-inv.purchase_cost.sum()),'forecast_demand':float(forecast.forecast_units.sum()),'simulated_incremental_contribution':float(k.loc['Budgeted replenishment','net_contribution']-k.loc['No replenishment','net_contribution']),'limitations':['Synthetic unconstrained demand; no real sales censoring','Known future prices and promotions assumed','Fixed model, rolling origins with actual history before each origin','Normal approximation to lead-time residuals; not calibrated stockout probability','Greedy purchasing heuristic, not globally optimal','Single replenishment simulation; not realized ROI','SHAP is not causal']}; js(summary,'Business_KPIs')
section('09 | SAVED ARTIFACTS & REFERENCE CONSISTENCY')
bundle={'model':models.get(best),'model_name':best,'features':FEATURES,'base_features':BASE,'lags':LAGS,'windows':WINDOWS,'history':Y[-28:],'series_ids':np.arange(N),'future_schedule':future,'panel':panel,'forecast_horizon':H,'service_level':SERVICE,'data_type':'synthetic','versions':{p:md.version(p) for p in ['numpy','pandas','catboost','lightgbm','xgboost','joblib']}}
joblib.dump(bundle,ROOT/'RetailSense_Model.joblib',compress=3); loaded=joblib.load(ROOT/'RetailSense_Model.joblib'); again=recursive_forecast(loaded['model_name'],loaded['history'],loaded['future_schedule'],loaded['model']); error=float(np.max(np.abs(again.forecast_units.to_numpy()-forecast.forecast_units.to_numpy()))); assert error<1e-5
csv(forecast[['day_index','series_id','forecast_units']],'Inference_Reference_Forecasts'); js({'status':'PASS','max_absolute_error':error,'rows_checked':len(again)},'Model_Consistency_Report'); js(bundle['versions'],'Package_Versions')
# Save the executable source for Phase 2 reuse; no notebook globals required.
if '__file__' in globals() and Path(__file__).is_file(): shutil.copy2(__file__,ROOT/'RetailSense_Phase1.py')
zip_path=shutil.make_archive(str(ROOT),'zip',ROOT); print('ZIP:',zip_path); print('Reference consistency: PASS',error); print('PHASE 1 COMPLETE'); display(pd.DataFrame([summary['test']]))

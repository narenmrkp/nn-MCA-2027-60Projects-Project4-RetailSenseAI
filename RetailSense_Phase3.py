"""RetailSense AI Phase 2 — no training. Run with --zip PATH; --check for smoke test."""
import argparse, pathlib, zipfile, tempfile, json, threading, uuid, shutil
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
print("[1/6] Importing dependencies...", flush=True)
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
import xgboost as xgb

ap=argparse.ArgumentParser(); ap.add_argument('--zip',required=True); ap.add_argument('--check',action='store_true'); ap.add_argument('--port',type=int,default=8004); args=ap.parse_args()
print("[2/6] Extracting archive...", flush=True)
root=pathlib.Path(tempfile.mkdtemp(prefix='retailsense_'))
with zipfile.ZipFile(args.zip) as z:
    if z.testzip(): raise ValueError('Corrupt archive')
    for n in z.namelist():
        if not (root/n).resolve().is_relative_to(root.resolve()): raise ValueError('Unsafe archive path')
    z.extractall(root)
root=next(root.rglob('RetailSense_Model.joblib')).parent
# Only load your own trusted Phase 1 archive: joblib is executable serialization.
b=joblib.load(root/'RetailSense_Model.joblib'); model=b['model']; name=b['model_name']; panel=b['panel'].sort_values('series_id'); plan=b['future_schedule'].copy(); hist=b['history']; features=b['features']
if name in ("XGBoost", "LightGBM"):
    model.set_params(n_jobs=2)
print("[3/6] Model loaded; reading reports...", flush=True)
def read(n): return pd.read_csv(root/(n+'.csv'))
inv=read('Inventory_Optimization_Report').set_index('series_id'); val=read('Validation_Forecast_Results'); val=val[val.model==name].copy(); val['err']=val.actual_units-val.forecast_units
actual=read('Retail_Demand_Dataset'); vm=read('Validation_Model_Comparison'); tm=read('Independent_Test_Model_Comparison'); kpi=json.loads((root/'Business_KPIs.json').read_text()); global_shap=read('Global_SHAP_Importance')
lock=threading.RLock(); records=[]; exports=pathlib.Path(tempfile.mkdtemp(prefix='retail_reports_')); latest={}
def feat(f,h):
    x=f[b['base_features']].copy()
    for l in b['lags']: x[f'lag_{l}']=h[-l]
    for w in b['windows']: x[f'mean_{w}']=h[-w:].mean(axis=0); x[f'std_{w}']=h[-w:].std(axis=0)
    return x[features].astype('float32')
def predict(f,h):
    if name=='Seasonal Naive': return h[-7]
    if name=='Moving Average': return h[-7:].mean(axis=0)
    with lock: return model.predict(feat(f,h))
def forecast(schedule=plan, history=hist):
    h=np.asarray(history,dtype=np.float32).copy(); rows=[]
    for _,f in schedule.groupby('day_index',sort=True):
        f=f.sort_values('series_id'); p=np.maximum(np.asarray(predict(f,h),dtype=np.float32),0)
        if not np.isfinite(p).all(): raise ValueError('Nonfinite prediction')
        r=f[['date','day_index','series_id','selling_price','unit_cost','lead_time']].copy(); r['forecast_units']=p; rows.append(r); h=np.vstack([h[-27:],p])
    return pd.concat(rows,ignore_index=True)
print("[4/6] Verifying 9000 forecasts...", flush=True)
base=forecast(); ref=read('Inference_Reference_Forecasts'); cmp=ref.merge(base,on=['day_index','series_id'],validate='one_to_one',suffixes=('_ref','_new')); error=float(np.max(np.abs(cmp.forecast_units_ref-cmp.forecast_units_new)))
if len(cmp)!=len(ref) or len(cmp)!=9000 or error>1e-4: raise RuntimeError(f'Reference verification failed: {len(cmp)} rows, error {error}')
verification={'status':'PASS','rows_checked':len(cmp),'max_absolute_error':error,'tolerance':1e-4}; print('REFERENCE VERIFICATION',verification,flush=True)
# Precompute validation residuals, without using test targets for inventory uncertainty.
print("[5/6] Computing inventory uncertainty...", flush=True)
residuals={}
for sid,g in val.groupby('series_id'):
    blocks=np.stack([a.sort_values('horizon_day').err.to_numpy() for _,a in g.groupby('origin')])
    cs=np.pad(np.cumsum(blocks,axis=1),((0,0),(1,0)))
    for L in range(1,15):
        e=(cs[:,L:]-cs[:,:-L]).ravel(); residuals[int(sid),L]=(float(e.mean()),max(float(e.std()),1e-6))
store_choices=[(f'{r.city} | Store {r.store_id}',int(r.store_id)) for r in panel.drop_duplicates('store_id').itertuples()]; product_choices=[(r.product_name,int(r.product_id)) for r in panel.drop_duplicates('product_id').itertuples()]
def sid_for(s,p): return int(panel[(panel.store_id==int(s))&(panel.product_id==int(p))].series_id.iloc[0])
def subset(sid,discount=-1,horizon=30):
    if discount<0: return base[base.series_id==sid].head(int(horizon)).copy()
    f=plan[plan.series_id==sid].copy(); f['discount']=discount/100; f['promotion']=int(discount>0); f['selling_price']=(f.base_price*(1-f.discount)).round(2); f['price_ratio']=f.selling_price/f.base_price
    return forecast(f,hist[:,sid:sid+1]).head(int(horizon))
def log(action,details,df=None):
    with lock:
        records.append({'time_utc':pd.Timestamp.now(tz='UTC').isoformat(),'action':action,**details})
        if df is not None: latest[action]=df.copy()
def figline(df,cols,title):
    fig,ax=plt.subplots(figsize=(9,3.5));
    for c in cols: ax.plot(pd.to_datetime(df.date),df[c],label=c)
    ax.set_title(title); ax.set_ylabel('Units'); ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); plt.close(fig); return fig
def bars(df,x,y,title):
    fig,ax=plt.subplots(figsize=(8,4)); ax.barh(df[x].astype(str),df[y],color='#7c3aed'); ax.set_title(title); fig.tight_layout(); plt.close(fig); return fig
def demand(s,p,h,discount):
    sid=sid_for(s,p); f=subset(sid,discount,h); total=float(f.forecast_units.sum()); log('demand',{'series_id':sid,'horizon':h,'discount':discount,'units':total},f)
    return f'### Forecast: {total:,.1f} units\nAverage/day: {total/len(f):,.1f} | Potential revenue: ₹{(f.forecast_units*f.selling_price).sum():,.2f}',figline(f,['forecast_units'],'Daily demand forecast'),f.round(3)
def inventory_row(sid,f,stock,L,service,order_cost=500,holding=.22):
    L=int(L); mu,sigma=residuals[sid,L]; lead=float(f.forecast_units.iloc[:L].sum()); ss=max(0.,mu+norm.ppf(service/100)*sigma); rop=lead+ss; cost=float(inv.loc[sid,'unit_cost']); daily=float(f.forecast_units.mean()); eoq=np.sqrt(2*daily*365*order_cost/(holding*cost)); need=max(0,int(np.ceil(rop-stock))); q=int(np.ceil(max(need,eoq))) if need else 0; risk=float(norm.sf((stock-lead-mu)/sigma))
    return dict(series_id=sid,on_hand=int(stock),lead_time=L,forecast_daily=daily,lead_demand=lead,safety_stock=ss,reorder_point=rop,EOQ=eoq,stockout_probability=risk,recommended_qty=q,unit_cost=cost,coverage_days=stock/max(daily,1e-6),overstock_flag=stock>f.forecast_units.sum(),priority_score=risk*max(float(inv.loc[sid,'base_price'])-cost,0)/cost)
def inventory(s,p,stock,L,service):
    sid=sid_for(s,p); r=inventory_row(sid,subset(sid),stock,L,service); df=pd.DataFrame([r]); log('inventory',r,df); return f"### {'REORDER' if r['recommended_qty'] else 'MONITOR'}\nEstimated lead-time stockout risk: {r['stockout_probability']:.1%} | Reorder point: {r['reorder_point']:.1f} | Order: {r['recommended_qty']} units\n\nNormal residual approximation; not calibrated probability.",df.round(3)
def allocate(budget,service,scale):
    rows=[]
    for sid,f in base.groupby('series_id'):
        rows.append(inventory_row(int(sid),f,int(inv.loc[sid,'on_hand']*scale),int(inv.loc[sid,'lead_time']),service))
    a=pd.DataFrame(rows).sort_values('priority_score',ascending=False); remaining=float(budget); qty=[]
    for r in a.itertuples():
        q=min(r.recommended_qty,max(0,int(np.floor((remaining+1e-8)/r.unit_cost)))); qty.append(q); remaining-=q*r.unit_cost
    a['allocated_qty']=qty; a['purchase_cost']=a.allocated_qty*a.unit_cost; assert a.purchase_cost.sum()<=budget+1e-6
    return a.merge(panel[['series_id','city','product_name']],on='series_id')
def optimize(budget,service,scale):
    a=allocate(budget,service,scale); spent=a.purchase_cost.sum(); log('budget',{'budget':budget,'spent':float(spent),'service':service,'stock_multiplier':scale},a); return f'### Allocated ₹{spent:,.2f}\nUnused ₹{budget-spent:,.2f} | SKU-store orders: {(a.allocated_qty>0).sum()}\n\nGreedy risk/margin heuristic, not a globally optimal solution.',a.round(3),bars(a.head(12),'product_name','purchase_cost','Top priority allocations')
def whatif(s,p,discount,stock,L,service):
    sid=sid_for(s,p); a=subset(sid); c=subset(sid,discount); f=a[['date','forecast_units']].rename(columns={'forecast_units':'baseline'}); f['scenario']=c.forecast_units.to_numpy(); r1=inventory_row(sid,a,stock,L,service); r2=inventory_row(sid,c,stock,L,service); d=pd.DataFrame([r1,r2],index=['Baseline','Scenario']).reset_index(names='scenario'); log('whatif',{'series_id':sid,'discount':discount,'baseline':float(f.baseline.sum()),'scenario':float(f.scenario.sum())},d); return f'### Demand change: {f.scenario.sum()-f.baseline.sum():+,.1f} units\nScenario discount applies every day; model association, not causal lift.',figline(f,['baseline','scenario'],'Baseline vs scenario'),d.round(3)
def explain(s,p,discount):
    sid=sid_for(s,p); f=plan[plan.series_id==sid].sort_values('day_index').head(1).copy()
    if discount>=0: f['discount']=discount/100; f['promotion']=int(discount>0); f['selling_price']=(f.base_price*(1-f.discount)).round(2); f['price_ratio']=f.selling_price/f.base_price
    x=feat(f,hist[:,sid:sid+1]);
    if name=='XGBoost':
        with lock: c=model.get_booster().predict(xgb.DMatrix(x),pred_contribs=True)[0]
    elif name=='LightGBM': c=model.booster_.predict(x,pred_contrib=True)[0]
    elif name=='CatBoost':
        from catboost import Pool
        c=model.get_feature_importance(Pool(x),type='ShapValues')[0]
    else: raise ValueError('Selected statistical baseline has no TreeSHAP')
    raw=float(model.predict(x)[0]); assert np.isclose(c.sum(),raw,atol=.002,rtol=1e-4); d=pd.DataFrame({'Feature':features,'Value':x.iloc[0].to_numpy(),'SHAP':c[:-1]}); d=d.sort_values('SHAP',key=abs,ascending=False); log('shap',{'series_id':sid,'raw_prediction':raw,'base_value':float(c[-1])},d); return f'### First-day raw forecast: {raw:.3f}\nBase value {c[-1]:.3f} + SHAP sum {c[:-1].sum():.3f}. Contributions are not causal.',bars(d.head(12),'Feature','SHAP','Local signed TreeSHAP'),d.round(4)
def simulate(budget,service,scale):
    a=allocate(budget,service,scale); rows=[]
    for r in a.itertuples():
        f=base[base.series_id==r.series_id];
        for label,q in [('No replenishment',0),('Budgeted replenishment',r.allocated_qty)]:
            stock=float(r.on_hand); sold=lost=revenue=margin=holding=0.
            for i,t in enumerate(f.itertuples()):
                if i==r.lead_time: stock+=q
                s=min(stock,t.forecast_units); stock-=s; sold+=s; lost+=t.forecast_units-s; revenue+=s*t.selling_price; margin+=s*(t.selling_price-r.unit_cost); holding+=stock*r.unit_cost*.22/365
            rows.append(dict(scenario=label,sold_units=sold,lost_units=lost,revenue=revenue,gross_margin=margin,holding_cost=holding,ordering_cost=500 if q else 0,purchase_cost=q*r.unit_cost,ending_inventory=stock))
    d=pd.DataFrame(rows).groupby('scenario').sum().reset_index(); d['fill_rate_pct']=100*d.sold_units/(d.sold_units+d.lost_units); d['net_contribution']=d.gross_margin-d.holding_cost-d.ordering_cost; delta=d.set_index('scenario').net_contribution; log('simulation',{'budget':budget,'incremental_contribution':float(delta['Budgeted replenishment']-delta['No replenishment'])},d); return f"### Incremental simulated contribution: ₹{delta['Budgeted replenishment']-delta['No replenishment']:,.2f}\nOne order per SKU-store, lost sales, deterministic forecast demand; not realized profit.",d.round(2),bars(d,'scenario','fill_rate_pct','Simulated fill rate (%)')
def analytics(kind):
    mapping={'Store':'store_id','Category':'category_id','Weekday':'dow','Promotion':'promotion'}; key=mapping[kind]; d=actual.groupby(key).demand_units.agg(['sum','mean','count']).reset_index(); return bars(d,key,'mean',f'Average demand by {kind}'),d.round(2)
def export():
    folder=exports/uuid.uuid4().hex; folder.mkdir();
    with lock:
        pd.DataFrame(records).to_csv(folder/'Prediction_History.csv',index=False)
        for key,df in latest.items(): df.to_csv(folder/(key+'.csv'),index=False)
    (folder/'Reference_Verification.json').write_text(json.dumps(verification,indent=2)); shutil.copy2(root/'Business_KPIs.json',folder); shutil.copy2(root/'Independent_Test_Model_Comparison.csv',folder); shutil.copy2(root/'Validation_Model_Comparison.csv',folder); shutil.copytree(root/'charts',folder/'phase1_charts'); shutil.copy2(__file__,folder/'RetailSense_Phase2.py'); return shutil.make_archive(str(folder),'zip',folder)
def history():
    with lock: return pd.DataFrame(records)

# Author: Narendra Nandyala — Former Jr Works Manager (Group-B Gazetted, Ministry of Defence, Govt of India)
from fastapi import FastAPI, Depends, HTTPException, Security
from fastapi.security import APIKeyHeader
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, ConfigDict
import secrets, hmac, uvicorn
from typing import Literal
from fastapi.responses import FileResponse
api_key=secrets.token_urlsafe(24)
header=APIKeyHeader(name='X-API-Key',auto_error=False)
def auth(key=Security(header)):
    if not key or not hmac.compare_digest(key,api_key): raise HTTPException(401,'Invalid API key')
app=FastAPI(title='RetailSense AI | Project 04/60',version='1.0',description='Synthetic retail forecasting and inventory decision support. No retraining. Author: Narendra Nandyala')
secure=[Depends(auth)]
class SKU(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    store_id:int=Field(ge=1,le=10)
    product_id:int=Field(ge=1,le=30)
class Forecast(SKU):
    horizon:int=Field(default=30,ge=1,le=30)
    discount:float=Field(default=-1,ge=-1,le=25)
class Inventory(SKU):
    stock:int=Field(default=100,ge=0,le=5000)
    lead_time:int=Field(default=7,ge=1,le=14)
    service:float=Field(default=95,ge=80,le=99)
class Scenario(Inventory):
    discount:float=Field(default=15,ge=0,le=25)
class Budget(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    budget:float=Field(default=1000000,ge=0,le=20000000)
    service:float=Field(default=95,ge=80,le=99)
    stock_multiplier:float=Field(default=1,ge=0,le=3)
class Batch(BaseModel):
    items:list[Forecast]=Field(min_length=1,max_length=20)
def rows(df): return json.loads(df.to_json(orient='records',date_format='iso'))
def sku(x):
    try: return sid_for(x.store_id,x.product_id)
    except IndexError: raise HTTPException(422,'Unknown store/product')
def output(x):
    if -1<x.discount<0: raise HTTPException(422,'Discount must be -1 or nonnegative')
    sid=sku(x); f=subset(sid,x.discount,x.horizon); total=float(f.forecast_units.sum()); return dict(series_id=sid,forecast_units=total,potential_revenue=float((f.forecast_units*f.selling_price).sum()),daily=rows(f))
@app.get('/health')
def health(): return {'status':'ok','verification':verification,'model':name}
@app.get('/model/info',dependencies=secure)
def info(): return {'model':name,'features':features,'series':len(panel),'stores':store_choices,'products':product_choices,'retrained':False}
@app.post('/forecast',dependencies=secure)
def single(x:Forecast): return output(x)
@app.post('/forecast/batch',dependencies=secure)
def batch(x:Batch): return {'results':[output(i) for i in x.items]}
@app.post('/inventory/analyze',dependencies=secure)
def analyze(x:Inventory):
    sid=sku(x); return rows(pd.DataFrame([inventory_row(sid,subset(sid),x.stock,x.lead_time,x.service)]))[0]
@app.post('/inventory/optimize',dependencies=secure)
def budget_api(x:Budget):
    a=allocate(x.budget,x.service,x.stock_multiplier); spent=float(a.purchase_cost.sum()); return {'budget':x.budget,'spent':spent,'unused':x.budget-spent,'orders':int((a.allocated_qty>0).sum()),'allocations':rows(a),'method':'greedy heuristic'}
@app.post('/what-if',dependencies=secure)
def scenario(x:Scenario):
    sid=sku(x); a=subset(sid); c=subset(sid,x.discount); aa=float(a.forecast_units.sum()); cc=float(c.forecast_units.sum()); return {'baseline':aa,'scenario':cc,'change':cc-aa,'inventory':rows(pd.DataFrame([inventory_row(sid,f,x.stock,x.lead_time,x.service) for f in (a,c)])),'causal':False}
@app.post('/explain',dependencies=secure)
def explain_api(x:Forecast):
    if -1<x.discount<0: raise HTTPException(422,'Invalid discount')
    with lock:
        explain(x.store_id,x.product_id,x.discount); r=records[-1].copy(); d=latest['shap'].copy()
    return {'raw_prediction':r['raw_prediction'],'base_value':r['base_value'],'contributions':rows(d),'causal':False}
@app.post('/business/simulate',dependencies=secure)
def sim(x:Budget):
    with lock:
        simulate(x.budget,x.service,x.stock_multiplier); r=records[-1].copy(); d=latest['simulation'].copy()
    return {'incremental_contribution':r['incremental_contribution'],'scenarios':rows(d),'simulated':True}
@app.get('/analytics',dependencies=secure)
def analytics_api(group:Literal['Store','Category','Weekday','Promotion']='Store'):
    key={'Store':'store_id','Category':'category_id','Weekday':'dow','Promotion':'promotion'}[group]; return {'group':group,'rows':rows(actual.groupby(key).demand_units.agg(['sum','mean','count']).reset_index())}
@app.get('/metrics',dependencies=secure)
def metrics(): return {'validation':rows(vm),'test':rows(tm),'kpis':kpi}
report=pathlib.Path('/content/RetailSense_API_Reports.zip' if pathlib.Path('/content').exists() else '/tmp/RetailSense_API_Reports.zip')
@app.get('/reports/download',dependencies=secure)
def download(): return FileResponse(report,filename=report.name)

print('Running automated API tests...',flush=True)
client=TestClient(app); H={'X-API-Key':api_key}; tests=[]; evidence={}
def test(label,path,body=None,status=200,check=lambda d:True,headers=H):
    t=time.perf_counter(); detail=''; ok=False
    try:
        r=client.get(path,headers=headers) if body is None else client.post(path,json=body,headers=headers)
        ok=r.status_code==status and (status!=200 or check(r.json())); detail=str(r.status_code)
        if ok and status==200: evidence[label]=r.json()
    except Exception as e: detail=repr(e)
    tests.append({'test':label,'passed':bool(ok),'detail':detail,'latency_ms':(time.perf_counter()-t)*1000}); print(label, 'PASS' if ok else 'FAIL',detail,flush=True)
a={'store_id':1,'product_id':1}; coffee_id=next(v for n,v in product_choices if n=='Coffee'); pulses_id=next(v for n,v in product_choices if n=='Pulses'); soft_id=next(v for n,v in product_choices if n=='Soft Drink')
test('health','/health',check=lambda d:d['verification']['rows_checked']==9000)
test('model','/model/info',check=lambda d:d['series']==300 and not d['retrained'])
test('missing key','/metrics',status=401,headers={}); test('wrong key','/metrics',status=401,headers={'X-API-Key':'wrong'})
test('rice parity','/forecast',a,check=lambda d:abs(d['forecast_units']-1585.3)<.1)
test('coffee parity','/forecast',{'store_id':2,'product_id':coffee_id},check=lambda d:abs(d['forecast_units']-2931.5)<.1)
test('one day','/forecast',{**a,'horizon':1},check=lambda d:len(d['daily'])==1)
test('seven days','/forecast',{**a,'horizon':7},check=lambda d:len(d['daily'])==7)
test('promotion forecast','/forecast',{**a,'discount':15},check=lambda d:d['forecast_units']>=0)
for field,value in [('store_id',0),('store_id',11),('product_id',0),('product_id',31),('horizon',0),('horizon',31),('discount',26),('discount',-2),('discount',-.5),('extra',1)]: test(f'invalid {field} {value}','/forecast',{**a,field:value},422)
test('batch','/forecast/batch',{'items':[a,{**a,'horizon':1}]},check=lambda d:len(d['results'])==2)
test('empty batch','/forecast/batch',{'items':[]},422)
test('oversize batch','/forecast/batch',{'items':[a]*21},422)
test('rice reorder','/inventory/analyze',a,check=lambda d:d['recommended_qty']==693)
test('pulses monitor','/inventory/analyze',{'store_id':5,'product_id':pulses_id,'stock':682},check=lambda d:d['recommended_qty']==0)
for field,value in [('stock',-1),('lead_time',0),('lead_time',15),('service',100)]: test('invalid inventory '+field+str(value),'/inventory/analyze',{**a,field:value},422)
test('budget zero','/inventory/optimize',{'budget':0},check=lambda d:d['spent']==0 and d['orders']==0)
test('budget 60 lakh','/inventory/optimize',{'budget':6000000},check=lambda d:abs(d['spent']-5999990.43)<.1 and d['spent']<=d['budget'])
test('negative budget','/inventory/optimize',{'budget':-1},422)
test('scenario parity','/what-if',{'store_id':9,'product_id':soft_id},check=lambda d:abs(d['change']-3081.45)<.2)
test('SHAP additivity','/explain',a,check=lambda d:abs(d['raw_prediction']-d['base_value']-sum(v['SHAP'] for v in d['contributions']))<.002)
test('simulation parity','/business/simulate',{},check=lambda d:abs(d['incremental_contribution']-924680.77)<1)
for group in ['Store','Category','Weekday','Promotion']: test('analytics '+group,'/analytics?group='+group,check=lambda d:sum(r['count'] for r in d['rows'])==219000)
test('invalid analytics','/analytics?group=unknown',status=422)
test('metrics','/metrics',check=lambda d:len(d['test'])==5)
test('OpenAPI','/openapi.json',check=lambda d:'/forecast' in d['paths'])
lat=[]
for _ in range(20):
    t=time.perf_counter(); r=client.post('/forecast',json=a,headers=H); r.raise_for_status(); lat.append((time.perf_counter()-t)*1000)
folder=pathlib.Path(tempfile.mkdtemp()); pd.DataFrame(tests).to_csv(folder/'API_Test_Report.csv',index=False); pd.DataFrame({'latency_ms':lat}).to_csv(folder/'Latency_Samples.csv',index=False)
summary={'passed':sum(t['passed'] for t in tests),'total':len(tests),'mean_ms':float(np.mean(lat)),'p95_ms':float(np.percentile(lat,95)),'benchmark':'20 sequential in-process HTTP requests, cached baseline forecast, excludes network'}
for filename,data in [('API_Test_Summary',summary),('Reference_Verification',verification),('API_Responses',evidence),('OpenAPI_Schema',app.openapi())]: (folder/(filename+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False))
shutil.copy2(__file__,folder/'RetailSense_Phase3.py'); shutil.make_archive(str(report.with_suffix('')),'zip',folder)
print('TEST SUMMARY',summary,flush=True); print('REPORT ZIP:',report,flush=True)
if not all(t['passed'] for t in tests): raise RuntimeError('Tests failed; inspect report before launch')
if not args.check:
    print('API KEY (keep private):',api_key,flush=True)
    from google.colab import output as colab_output
    print('Open Swagger via Colab port proxy; append /docs to the opened URL if needed.',flush=True)
    colab_output.serve_kernel_port_as_window(args.port,path='/docs')
    uvicorn.run(app,host='0.0.0.0',port=args.port)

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
import gradio as gr
import matplotlib.pyplot as plt
from scipy.stats import norm
import xgboost as xgb

ap=argparse.ArgumentParser(); ap.add_argument('--zip',required=True); ap.add_argument('--check',action='store_true'); args=ap.parse_args()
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
css=''' .input-panel {background:#ffedd5 !important; padding:16px; border-radius:14px;} .output-panel {background:#ede9fe !important; padding:16px; border-radius:14px;} .hero {background:linear-gradient(110deg,#4c1d95,#7c3aed);color:white;padding:22px;border-radius:14px;} .hero h1,.hero p {color:white!important;} '''
def selectors(): return gr.Dropdown(store_choices,value=1,label='Retail store'),gr.Dropdown(product_choices,value=1,label='Product')
def budget_inputs(): return gr.Slider(0,20000000,value=1000000,step=100000,label='Purchase budget (INR)'),gr.Slider(80,99,value=95,step=1,label='Service level (%)'),gr.Slider(0,3,value=1,step=.1,label='Initial stock multiplier')
print("[6/6] Building Gradio interface...", flush=True)
with gr.Blocks(title='RetailSense AI') as app:
    gr.HTML('<div class="hero"><h1>RetailSense AI | Project 04 / 60</h1><p>Retail Demand Forecasting & Inventory Intelligence</p><p>Author: Narendra Nandyala, Ex-Jr Works Manager (Group-B Gazetted, Ministry of Defence)</p></div>')
    gr.Markdown(f'**Reference verification: PASS — {len(cmp):,} rows | Max error {error:.8f} | Model: {name}**  \nSynthetic data • Forecast scenarios only • No retraining')
    with gr.Tab('01 Executive Dashboard'):
        gr.Markdown(f"### {kpi['records']:,} historical records | {kpi['series']} SKU-store series | 30-day demand: {base.forecast_units.sum():,.0f} units\nTest WAPE: {kpi['test']['WAPE_pct']:.2f}% | R²: {kpi['test']['R2']:.4f}")
        gr.Image(str(root/'charts/Future_Forecast.png'),label='Network forecast',interactive=False); gr.Dataframe(read('Business_Scenario_Comparison'),interactive=False)
    with gr.Tab('02 Demand Forecast'):
        with gr.Row():
            with gr.Column(elem_classes=['input-panel']):
                s,p=selectors(); h=gr.Slider(1,30,value=30,step=1,label='Days'); disc=gr.Slider(-1,25,value=-1,step=1,label='Discount % (-1 = saved schedule)'); btn=gr.Button('Generate forecast',variant='primary')
            with gr.Column(elem_classes=['output-panel']): o=gr.Markdown(); plot=gr.Plot(); table=gr.Dataframe()
        btn.click(demand,[s,p,h,disc],[o,plot,table])
    with gr.Tab('03 Inventory Intelligence'):
        with gr.Row():
            with gr.Column(elem_classes=['input-panel']):
                s,p=selectors(); stock=gr.Slider(0,5000,value=100,step=1,label='On-hand units'); L=gr.Slider(1,14,value=7,step=1,label='Lead time days'); service=gr.Slider(80,99,value=95,step=1,label='Service level %'); btn=gr.Button('Analyze inventory',variant='primary')
            with gr.Column(elem_classes=['output-panel']): o=gr.Markdown(); table=gr.Dataframe()
        btn.click(inventory,[s,p,stock,L,service],[o,table])
    with gr.Tab('04 Budget Optimizer'):
        with gr.Row():
            with gr.Column(elem_classes=['input-panel']): budget,service,scale=budget_inputs(); btn=gr.Button('Optimize purchasing',variant='primary')
            with gr.Column(elem_classes=['output-panel']): o=gr.Markdown(); table=gr.Dataframe(); plot=gr.Plot()
        btn.click(optimize,[budget,service,scale],[o,table,plot])
    with gr.Tab('05 What-if Analysis'):
        with gr.Row():
            with gr.Column(elem_classes=['input-panel']):
                s,p=selectors(); disc=gr.Slider(0,25,value=15,step=1,label='Scenario discount %'); stock=gr.Slider(0,5000,value=100,step=1,label='On-hand units'); L=gr.Slider(1,14,value=7,step=1,label='Lead time days'); service=gr.Slider(80,99,value=95,step=1,label='Service level %'); btn=gr.Button('Compare scenarios',variant='primary')
            with gr.Column(elem_classes=['output-panel']): o=gr.Markdown(); plot=gr.Plot(); table=gr.Dataframe()
        btn.click(whatif,[s,p,disc,stock,L,service],[o,plot,table])
    with gr.Tab('06 Model Performance'):
        gr.Markdown('### Validation selection and independent test'); gr.Dataframe(vm.round(4),label='Validation',interactive=False); gr.Dataframe(tm.round(4),label='Independent test',interactive=False); gr.Image(str(root/'charts/Model_Comparison.png'),interactive=False); gr.Image(str(root/'charts/Holdout_Actual_vs_Forecast.png'),interactive=False); gr.Dataframe(read('Horizon_Metrics').round(4),label='Horizon metrics',interactive=False)
    with gr.Tab('07 Explainable AI'):
        gr.Image(str(root/'charts/SHAP_Importance.png'),label='Saved global TreeSHAP',interactive=False); gr.Dataframe(global_shap,interactive=False)
        with gr.Row():
            with gr.Column(elem_classes=['input-panel']): s,p=selectors(); disc=gr.Slider(-1,25,value=-1,step=1,label='Discount % (-1 = saved schedule)'); btn=gr.Button('Explain first-day forecast',variant='primary')
            with gr.Column(elem_classes=['output-panel']): o=gr.Markdown(); plot=gr.Plot(); table=gr.Dataframe()
        btn.click(explain,[s,p,disc],[o,plot,table])
    with gr.Tab('08 Retail Analytics'):
        kind=gr.Radio(['Store','Category','Weekday','Promotion'],value='Store',label='Group by'); btn=gr.Button('Analyze historical demand'); plot=gr.Plot(); table=gr.Dataframe(); btn.click(analytics,kind,[plot,table]); gr.Image(str(root/'charts/Daily_Demand.png'),interactive=False)
    with gr.Tab('09 Business Simulator'):
        with gr.Row():
            with gr.Column(elem_classes=['input-panel']): budget,service,scale=budget_inputs(); btn=gr.Button('Run business simulation',variant='primary')
            with gr.Column(elem_classes=['output-panel']): o=gr.Markdown(); table=gr.Dataframe(); plot=gr.Plot()
        btn.click(simulate,[budget,service,scale],[o,table,plot])
    with gr.Tab('10 Reports & Downloads'):
        gr.Markdown('### Session prediction history and latest result per module\nDownload before ending the runtime. Use only synthetic data; session history is shared across visitors to this demo.')
        btn=gr.Button('Refresh history'); table=gr.Dataframe(); btn.click(history,None,table); btn=gr.Button('Build downloadable ZIP',variant='primary'); file=gr.File(); btn.click(export,None,file)
if args.check:
    print(demand(1,1,30,-1)[0]); print(inventory(1,1,100,7,95)[0]); print(optimize(1000000,95,1)[0]); print(whatif(1,1,15,100,7,95)[0]); print(explain(1,1,-1)[0]); analytics('Store'); print(simulate(1000000,95,1)[0]); print(export()); print('SMOKE TEST PASS')
else:
    import secrets
    password=secrets.token_urlsafe(12); print('Gradio login: retail / '+password,flush=True)
    app.queue(default_concurrency_limit=1).launch(share=True,inline=True,debug=True,auth=('retail',password),css=css,theme=gr.themes.Soft(primary_hue='violet',secondary_hue='orange'),show_error=True)

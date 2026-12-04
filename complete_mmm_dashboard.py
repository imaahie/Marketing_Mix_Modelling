"""Educational MMM using simulated weekly data. Run as one Colab cell or Python script."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from scipy.optimize import minimize
from pathlib import Path

# 1. Generate reproducible synthetic weekly data
rng = np.random.default_rng(42)
n = 156
channels = ['Google', 'Facebook', 'TV', 'Email', 'YouTube']
decay = np.array([.3, .4, .7, .2, .5])
scale = np.array([30000, 25000, 70000, 6000, 25000])
true_effect = np.array([90000, 70000, 120000, 45000, 60000])
low = [5000, 4000, 10000, 1000, 3000]
high = [30000, 25000, 50000, 8000, 20000]

def adstock(x, rate):
    result = np.zeros(len(x))
    for i, value in enumerate(x):
        result[i] = value + (rate * result[i-1] if i else 0)
    return result

def saturation(x, s):
    return -np.expm1(-x / s)

df = pd.DataFrame({'Date': pd.date_range('2023-01-01', periods=n, freq='W')})
for c, lo, hi in zip(channels, low, high):
    df[c] = rng.integers(lo, hi, n)
df['Promotion'] = rng.binomial(1, .2, n)
df['Trend'] = np.arange(n)
df['Seasonality'] = np.sin(2*np.pi*df['Trend']/52)
df['Revenue'] = (150000 + 200*df['Trend'] + 15000*df['Seasonality']
                 + 25000*df['Promotion'] + rng.normal(0, 8000, n))
for c, d, s, b in zip(channels, decay, scale, true_effect):
    df['Revenue'] += b * saturation(adstock(df[c].to_numpy(), d), s)

# 2. Data quality checks
assert not df.isna().any().any(), 'Missing values detected'
assert not df['Date'].duplicated().any(), 'Duplicate weeks detected'
assert (df[channels] >= 0).all().all(), 'Negative spend detected'
df = df.sort_values('Date').reset_index(drop=True)
assert df['Date'].diff().dropna().eq(pd.Timedelta(days=7)).all()
# print('Data quality checks passed:', len(df), 'weeks')

# 3. Feature engineering (fixed, known simulation parameters)
media = [c + '_transformed' for c in channels]
for c, f, d, s in zip(channels, media, decay, scale):
    df[f] = saturation(adstock(df[c].to_numpy(), d), s)
features = media + ['Promotion', 'Trend', 'Seasonality']
X, y = df[features], df['Revenue']
cut = int(n * .8)
Xtr, Xte = X.iloc[:cut], X.iloc[cut:]
ytr, yte = y.iloc[:cut], y.iloc[cut:]

# 4. Cross-validation on training data only
cv = TimeSeriesSplit(n_splits=5)
cv_scores = []
for a, b in cv.split(Xtr):
    m = LinearRegression().fit(Xtr.iloc[a], ytr.iloc[a])
    cv_scores.append(r2_score(ytr.iloc[b], m.predict(Xtr.iloc[b])))
model = LinearRegression().fit(Xtr, ytr)
pred = model.predict(Xte)
r2 = r2_score(yte, pred)
rmse = np.sqrt(mean_squared_error(yte, pred))
mape = np.mean(np.abs((yte.to_numpy()-pred)/yte.to_numpy()))*100
# print(f'Holdout R2: {r2:.4f}\nRMSE: INR {rmse:,.2f}\nMAPE: {mape:.2f}%\nMean training CV R2: {np.mean(cv_scores):.4f}')

# 5. Statistical diagnostics on training data
Z = sm.add_constant(Xtr)
ols = sm.OLS(ytr, Z).fit(cov_type='HC3')
# print(ols.summary())
vif = pd.Series([variance_inflation_factor(Z.to_numpy(), i) for i in range(1, Z.shape[1])], index=features)
# print('VIF:\n', vif.round(2))
# print('Durbin-Watson:', round(durbin_watson(ols.resid), 3))
# print('Breusch-Pagan p-value:', round(het_breuschpagan(ols.resid, Z)[1], 4))

# 6. Model-attributed revenue and ROAS on holdout weeks
coef = pd.Series(model.coef_, index=features)
contribution = Xte[media].mul(coef[media], axis=1).sum().to_numpy()
spend = df[channels].iloc[cut:].sum().to_numpy()
results = pd.DataFrame({'Channel': channels, 'Attributed_Revenue': contribution, 'Spend': spend, 'ROAS': contribution/spend})
# print('\nChannel performance (holdout):\n', results.round(2).to_string(index=False))

# 7. Fixed-budget steady-state optimisation; train-period spending baseline
current = df[channels].iloc[:cut].mean().to_numpy()
budget = current.sum()
weights = current / budget
beta = coef[media].to_numpy()
def expected_media_revenue(w):
    return float(beta @ saturation(w*budget/(1-decay), scale))
opt = minimize(lambda w: -expected_media_revenue(w)/budget, weights,
               method='SLSQP', bounds=list(zip(.7*weights, 1.3*weights)),
               constraints=[{'type':'eq','fun':lambda w: w.sum()-1}],
               options={'ftol':1e-12, 'maxiter':1000})
if not opt.success:
    raise RuntimeError(opt.message)
assert np.isclose(opt.x.sum(), 1)
comparison = pd.DataFrame({'Channel':channels, 'Current_Budget':current, 'Optimised_Budget':opt.x*budget})
base, improved = expected_media_revenue(weights), expected_media_revenue(opt.x)
uplift = (improved/base-1)*100
# print('\nWeekly budget allocation:\n', comparison.round(2).to_string(index=False))
# print(f'Weekly budget: INR {budget:,.2f}\nProjected steady-state MEDIA revenue uplift: {uplift:.2f}%')

# 8. Visualisations and exports
out = Path('mmm_results'); out.mkdir(exist_ok=True)
def finish(name):
    plt.tight_layout(); plt.savefig(out / (name+'.png'), dpi=150); plt.close()
plt.figure(figsize=(9,4)); df[channels].sum().sort_values().plot.barh(); plt.xlabel('Spend (INR)'); plt.title('Total marketing spend'); finish('spend')
plt.figure(figsize=(10,4)); plt.plot(df['Date'], y); plt.ylabel('Revenue (INR)'); plt.title('Weekly revenue'); finish('revenue')
plt.figure(figsize=(10,4)); plt.plot(df['Date'].iloc[cut:], yte, label='Actual'); plt.plot(df['Date'].iloc[cut:], pred, label='Predicted'); plt.legend(); plt.ylabel('Revenue (INR)'); plt.title('Holdout predictions'); finish('predictions')
plt.figure(figsize=(9,4)); results.set_index('Channel')['ROAS'].sort_values().plot.barh(); plt.xlabel('Attributed revenue / spend'); plt.title('Holdout ROAS'); finish('roas')
plt.figure(figsize=(9,4)); comparison.set_index('Channel').plot.bar(ax=plt.gca()); plt.ylabel('Weekly budget (INR)'); plt.title('Current vs optimised budget'); plt.xticks(rotation=0); finish('budget')
plt.figure(figsize=(9,4)); plt.plot(df['Date'].iloc[cut:], yte.to_numpy()-pred); plt.axhline(0, linestyle='--'); plt.title('Holdout residuals'); plt.ylabel('Actual minus predicted (INR)'); finish('residuals')
df[['Date']+channels+['Promotion','Trend','Seasonality','Revenue']].to_csv(out/'marketing_data.csv', index=False)
results.to_csv(out/'channel_performance.csv', index=False)
comparison.to_csv(out/'budget_allocation.csv', index=False)
pd.DataFrame({'Date':df['Date'].iloc[cut:], 'Actual':yte, 'Predicted':pred}).to_csv(out/'predictions.csv',index=False)
pd.DataFrame([{'R2':r2,'RMSE':rmse,'MAPE_percent':mape,'CV_R2':np.mean(cv_scores),'Media_uplift_percent':uplift}]).to_csv(out/'metrics.csv',index=False)
(out/'model_summary.txt').write_text(ols.summary().as_text(), encoding='utf-8')
# print('\nSaved outputs to', out.resolve())

# 9. Interactive dashboard directly from live model variables (no CSV reads)
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from IPython.display import display, HTML
from sklearn.preprocessing import StandardScaler

scaled = sm.add_constant(pd.DataFrame(StandardScaler().fit_transform(Xtr), columns=features, index=Xtr.index))
scaled_condition = np.linalg.cond(scaled)
roas = results.Attributed_Revenue.sum() / results.Spend.sum()
fig = make_subplots(rows=4, cols=2,
    specs=[[{'type':'indicator'}, {'type':'indicator'}],
           [{'type':'xy','colspan':2}, None],
           [{'type':'xy'}, {'type':'domain'}],
           [{'type':'xy'}, {'type':'xy'}]],
    subplot_titles=('Holdout R²','Prediction error (MAPE)', 'Actual vs predicted revenue • holdout', 'Channel ROAS','Attributed revenue share','Weekly budget allocation','Holdout residuals'),
    row_heights=[.16,.30,.27,.27], vertical_spacing=.09, horizontal_spacing=.14)
navy, teal, grey = '#17365d', '#159a9c', '#a9b9cb'
fig.add_trace(go.Indicator(mode='number',value=r2,number={'valueformat':'.1%','font':{'color':teal,'size':44}}),1,1)
fig.add_trace(go.Indicator(mode='number',value=mape,number={'suffix':'%','valueformat':'.2f','font':{'color':teal,'size':44}}),1,2)
for values,name,color,dash in [(yte,'Actual',navy,'solid'),(pred,'Predicted',teal,'dash')]:
    fig.add_trace(go.Scatter(x=df.Date.iloc[cut:],y=values,name=name,line={'color':color,'dash':dash,'width':2.5}),2,1)
c=results.sort_values('ROAS')
fig.add_trace(go.Bar(x=c.ROAS,y=c.Channel,orientation='h',marker_color=teal,text=c.ROAS.round(2),texttemplate='%{text:.2f}x',textposition='outside',showlegend=False),3,1)
fig.add_trace(go.Pie(labels=results.Channel,values=results.Attributed_Revenue,hole=.55,showlegend=False,textinfo='label+percent'),3,2)
for col,name,color in [('Current_Budget','Current',grey),('Optimised_Budget','Optimised',navy)]:
    fig.add_trace(go.Bar(x=comparison.Channel,y=comparison[col],name=name,marker_color=color),4,1)
fig.add_trace(go.Scatter(x=df.Date.iloc[cut:],y=yte.to_numpy()-pred,mode='lines+markers',marker_color=teal,showlegend=False),4,2)
fig.update_yaxes(zeroline=True,zerolinewidth=2,zerolinecolor=grey,row=4,col=2)
fig.update_xaxes(range=[0,c.ROAS.max()*1.25],row=3,col=1)
for row,col in [(2,1),(4,1),(4,2)]: fig.update_yaxes(tickprefix='₹',row=row,col=col)
fig.update_layout(template='plotly_white',height=1250,barmode='group',paper_bgcolor='#f3f6fa',font={'family':'Arial','color':navy},margin={'t':80,'b':50,'l':75,'r':60},title={'text':'Marketing Intelligence | Model & Media Performance','x':.03},legend={'orientation':'h','y':-0.04})

# 10. Styled summary and model diagnostics, included in the offline HTML report
best=results.loc[results.ROAS.idxmax(),'Channel']
leader=results.loc[results.Attributed_Revenue.idxmax(),'Channel']
metrics=[('Overall ROAS',f'{roas:.2f}x'),('Projected media uplift',f'{uplift:+.2f}%'),('Weekly budget',f'₹{budget:,.0f}'),('Training CV R²',f'{np.mean(cv_scores):.2%}'),('Holdout RMSE',f'₹{rmse:,.0f}'),('Training R²',f'{ols.rsquared:.2%}')]
diagnostics=pd.DataFrame({'Diagnostic':['Maximum VIF','Durbin-Watson','Breusch-Pagan p-value','Raw condition number','Scaled condition number','Overall F-test p-value'],'Value':[vif.max(),durbin_watson(ols.resid),het_breuschpagan(ols.resid,Z)[1],ols.condition_number,scaled_condition,ols.f_pvalue]})
coef_table=pd.DataFrame({'Coefficient':ols.params,'p-value':ols.pvalues,'CI lower':ols.conf_int()[0],'CI upper':ols.conf_int()[1]})
css='<style>.mmm{font-family:Arial,sans-serif;color:#17365d;background:#f3f6fa;padding:24px;border-radius:12px}.mmm h1{background:#17365d;color:white;padding:22px;border-radius:10px}.mmm .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}.mmm .kpi{background:white;border-top:4px solid #159a9c;padding:16px;border-radius:8px}.mmm .kpi strong{display:block;font-size:26px;margin-top:8px}.mmm table{border-collapse:collapse;width:100%;background:white;margin-bottom:20px}.mmm td,.mmm th{padding:10px;border-bottom:1px solid #dce4ec;text-align:right}.mmm th{background:#17365d;color:white}.mmm details{margin:15px 0}.mmm pre{overflow:auto;white-space:pre-wrap}</style>'
header=css+'<div class="mmm"><h1>Marketing Intelligence Dashboard</h1><p>156 simulated weeks | 124 training · 32 holdout | INR</p><div class="kpis">'+''.join(f'<div class="kpi">{label}<strong>{value}</strong></div>' for label,value in metrics)+'</div></div>'
footer='<div class="mmm"><h2>Channel performance</h2>'+results.to_html(index=False,float_format=lambda v:f'{v:,.2f}')+'<h2>Weekly budget allocation</h2>'+comparison.to_html(index=False,float_format=lambda v:f'{v:,.2f}')+'<h2>Statistical diagnostics</h2>'+diagnostics.to_html(index=False,float_format=lambda v:f'{v:.4g}')+'<h2>Business findings</h2>'+f'<p>{best} has the highest estimated ROAS; {leader} has the highest attributed revenue. The fixed-budget scenario projects {uplift:.2f}% higher steady-state media revenue.</p><p>Data quality checks passed. Synthetic data with known transformation parameters; attribution is not causal. Budget estimates are illustrative, not actual business outcomes. Scaling diagnostics do not prove model validity.</p>'+'<details><summary>Full regression report and confidence intervals</summary>'+coef_table.to_html(float_format=lambda v:f'{v:.4g}')+'<pre>'+ols.summary().as_text()+'</pre></details></div>'
report=Path('marketing_dashboard.html')
report.write_text('<!DOCTYPE html><html><head><meta charset="utf-8"><title>Marketing Intelligence Dashboard</title></head><body>'+header+fig.to_html(full_html=False,include_plotlyjs=True)+footer+'</body></html>',encoding='utf-8')
if 'get_ipython' in globals():
    display(HTML(header))
    fig.show(renderer='colab' if 'google.colab' in __import__('sys').modules else None)
    display(HTML(footer))
print('Dashboard saved:',report.resolve())
print(f'Holdout R2: {r2:.4f} | MAPE: {mape:.2f}% | Media uplift: {uplift:.2f}%')

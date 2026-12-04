from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Bengaluru Housing Intelligence", page_icon="⌂", layout="wide", initial_sidebar_state="expanded")
DATA_PATH = Path(__file__).with_name("Bengaluru_House_Data.csv")
BLUE, CYAN = "#FFCCB8", "#FFDBB0"
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#FFFAD3;--panel:#FFDBB0;--accent:#FFCCB8;--ink:#353127;--muted:#5D5243;--line:#E4D8B7}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:#353127}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:#FFFAD3;color:#353127}
[data-testid="stHeader"]{background:#FFFAD3}
[data-testid="stSidebar"]{background:#FFFAD3;border-right:1px solid #E4D8B7}
.brand{font:800 15px Manrope;letter-spacing:.1em;padding:8px 0 3px;color:#353127}
.brand-sub,.eyebrow,.metric-label{text-transform:uppercase;letter-spacing:.13em}
.brand-sub{color:#5D5243;font-size:10px;margin-bottom:30px}
.eyebrow{color:#5D5243;font-size:10px;font-weight:700}
.hero-title{font:800 clamp(32px,4vw,49px)/1.07 Manrope;letter-spacing:-.045em;margin:8px 0 11px;color:#353127}
.hero-copy{color:#5D5243;font-size:14px;max-width:640px;line-height:1.7}
.surface{background:#FFDBB0;border:1px solid #E8C69F;border-radius:14px;padding:22px 24px;box-shadow:0 6px 18px rgba(74,58,37,.06)}
.metric-label{color:#5D5243;font-size:11px;font-weight:700}
.metric-value{font:750 28px Manrope;color:#353127;margin-top:8px;letter-spacing:-.04em}
.metric-note,.section-copy{font-size:12px;color:#5D5243;margin-top:5px}
.section-title{font:700 19px Manrope;margin:0 0 3px;color:#353127}
.section-copy{margin:0 0 18px}
.result-card{background:#FFCCB8;border:1px solid #E8B8A4;border-radius:16px;padding:26px;min-height:170px;box-shadow:0 6px 18px rgba(74,58,37,.06)}
.result-card .eyebrow{color:#5D5243}
.result-number{font:800 clamp(38px,4vw,54px)/1 Manrope;letter-spacing:-.055em;margin:12px 0;color:#353127}
.pill{display:inline-block;border:1px solid #D9AA93;border-radius:20px;padding:5px 10px;color:#514438;font-size:10px;text-transform:uppercase}
.foot{color:#5D5243;font-size:11px;border-top:1px solid #E4D8B7;padding-top:14px;margin-top:28px}
div[data-testid="stForm"]{background:#FFDBB0;border:1px solid #E8C69F;border-radius:14px;padding:20px 22px 18px}
div[data-testid="stMetric"]{background:#FFDBB0;border:1px solid #E8C69F;border-radius:14px;padding:17px 18px}
div[data-testid="stMetricLabel"]{color:#5D5243;font-size:11px}
div[data-testid="stMetricValue"]{color:#353127;font-family:Manrope;font-size:27px}
.stButton>button,.stFormSubmitButton>button,[data-testid="stDownloadButton"]>button{border:1px solid #E8B8A4!important;border-radius:10px!important;color:#5A3E34!important;font-weight:700!important;background:#FFCCB8!important;box-shadow:0 4px 12px rgba(74,58,37,.08)!important;min-height:44px;transition:transform .16s ease,box-shadow .16s ease,background .16s ease}
.stButton>button:hover,.stFormSubmitButton>button:hover,[data-testid="stDownloadButton"]>button:hover{background:#F7BFA9!important;border-color:#D9AA93!important;transform:translateY(-1px);box-shadow:0 7px 16px rgba(74,58,37,.12)!important}
div[data-baseweb="select"]>div,div[data-baseweb="select"]>div>div,div[data-baseweb="select"] *{background-color:#FFFAD3!important;color:#353127!important;border-color:#D8C9A4!important;border-radius:9px!important}div[data-baseweb="select"] svg{fill:#514438!important}div[data-baseweb="popover"],div[role="listbox"]{background:#FFDBB0!important;color:#353127!important}div[role="option"]{color:#353127!important}div[role="option"]:hover{background:#FFCCB8!important}
.stNumberInput input{background:#FFFAD3!important;border-color:#D8C9A4!important;border-radius:9px!important;color:#353127!important}
[data-testid="stNumberInput"] button{background:#FFCCB8!important;color:#5A3E34!important;border-color:#E8B8A4!important}
label{color:#514438!important;font-size:12px!important}
div[data-testid="stExpander"]{border-color:#E4D8B7;border-radius:10px}
[data-testid="stTabs"] button,[data-testid="stTabs"] button p{color:#514438!important;opacity:1!important}[data-testid="stCaptionContainer"]{color:#5D5243!important}
div[data-testid="stRadio"] input:checked+div{background-color:#FFCCB8!important;border-color:#D9AA93!important}
div[data-testid="stRadio"] label{color:#514438!important;font-weight:600}
.stButton>button:focus,.stFormSubmitButton>button:focus{outline:3px solid rgba(217,170,147,.45)!important;outline-offset:2px}
div[data-testid="stMetric"]{transition:transform .16s ease,box-shadow .16s ease}div[data-testid="stMetric"]:hover{transform:translateY(-2px);box-shadow:0 9px 18px rgba(74,58,37,.09)}
[data-testid="stSidebar"] .surface{color:#353127}
@media(max-width:800px){.surface{padding:17px;border-radius:12px}.result-card{padding:20px}}
</style>''',unsafe_allow_html=True)

def to_sqft(v):
    if pd.isna(v):return np.nan
    s=str(v).strip().replace(',','')
    if 'meter' in s.lower():
        m=re.search(r'\d+(?:\.\d+)?',s);return float(m.group())*10.7639 if m else np.nan
    m=re.fullmatch(r'(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)',s)
    if m:return (float(m.group(1))+float(m.group(2)))/2
    try:return float(s)
    except ValueError:return np.nan

@st.cache_resource(show_spinner="Preparing the Bengaluru market model…")
def prepare():
    raw=pd.read_csv(DATA_PATH);d=raw.copy()
    d.location=d.location.fillna(d.location.mode().iloc[0]).astype(str).str.strip();d['size']=d['size'].fillna(d['size'].mode().iloc[0]).astype(str)
    d['bedrooms']=pd.to_numeric(d['size'].str.extract(r'(\d+)')[0],errors='coerce')
    d['size_type']=d['size'].str.extract(r'(BHK|Bedroom|RK)',flags=re.I,expand=False).str.upper().fillna('BHK')
    d['sqft']=d.total_sqft.map(to_sqft);d['bathroom']=pd.to_numeric(d.bath,errors='coerce');d['bathroom']=d.bathroom.fillna(d.bathroom.median())
    d['balcony']=pd.to_numeric(d.balcony,errors='coerce');d.balcony=d.balcony.fillna(d.balcony.median());d.price=pd.to_numeric(d.price,errors='coerce')
    d.area_type=d.area_type.fillna('Super built-up  Area');d=d.dropna(subset=['sqft','price','bedrooms']).drop_duplicates()
    counts=d.location.value_counts();d.location=d.location.where(d.location.map(counts)>3,'other')
    d=d[(d.sqft/d.bedrooms>=300)&(d.bathroom<=d.bedrooms+2)].copy();pps=d.price*100000/d.sqft
    stats=d.assign(_pps=pps).groupby('location')._pps.agg(['mean','std']);mu=d.location.map(stats['mean']);sd=d.location.map(stats['std'])
    d=d[sd.isna()|((pps>mu-sd)&(pps<=mu+sd))].copy()
    X=d[['area_type','location','bathroom','balcony','sqft','bedrooms','size_type']];y=d.price.astype(float)
    xt,xv,yt,yv=train_test_split(X,y,test_size=.2,random_state=42);log=np.log1p(yt);base=float(log.mean())
    loc=pd.DataFrame({'loc':xt.location,'y':log}).groupby('loc').y.agg(['mean','count'])
    def enc(s):return s.map((loc['mean']*loc['count']+base*20)/(loc['count']+20)).fillna(base)
    def matrix(a,e):
        z=a[['bathroom','balcony','sqft','bedrooms']].copy();z['location_target']=e.to_numpy()
        return pd.concat([z.reset_index(drop=True),pd.get_dummies(a[['area_type','size_type']],dtype=float).reset_index(drop=True)],axis=1)
    train=matrix(xt,enc(xt.location));test=matrix(xv,enc(xv.location)).reindex(columns=train.columns,fill_value=0)
    model=RandomForestRegressor(n_estimators=180,max_depth=20,min_samples_leaf=2,random_state=42,n_jobs=-1).fit(train,log)
    pred=np.maximum(0,np.expm1(model.predict(test)));return {'raw':raw,'df':d,'model':model,'columns':list(train.columns),'loc':loc,'base':base,'mae':mean_absolute_error(yv,pred),'rmse':np.sqrt(mean_squared_error(yv,pred)),'r2':r2_score(yv,pred),'actual':yv.to_numpy(),'pred':pred,'locations':sorted(d.location.unique()),'areas':sorted(d.area_type.unique()),'types':sorted(d.size_type.unique())}

def estimate(b,location,sqft,bedrooms,bathrooms,balcony,area_type,size_type):
    name=location if location in b['loc'].index else 'other';base=b['base'];e=base
    if name in b['loc'].index:
        q=b['loc'].loc[name];e=(q['mean']*q['count']+base*20)/(q['count']+20)
    vals={'bathroom':bathrooms,'balcony':balcony,'sqft':sqft,'bedrooms':bedrooms,'location_target':e}
    vals.update({c:float(c==f'area_type_{area_type}') for c in b['columns'] if c.startswith('area_type_')});vals.update({c:float(c==f'size_type_{size_type}') for c in b['columns'] if c.startswith('size_type_')})
    row=pd.DataFrame([[vals.get(c,0) for c in b['columns']]],columns=b['columns']);return float(np.expm1(b['model'].predict(row)[0]))

def lakh(x):return f'₹{x:,.1f} L'
def layout(height=320):return {'height':height,'margin':dict(l=12,r=16,t=10,b=12),'paper_bgcolor':'rgba(0,0,0,0)','plot_bgcolor':'rgba(0,0,0,0)','font':{'family':'DM Sans','color':'#51483D','size':12},'xaxis':{'gridcolor':'#E4D8B7','zerolinecolor':'#D8C9A4','tickfont':{'color':'#514438','size':11},'title_font':{'color':'#353127','size':12}},'yaxis':{'gridcolor':'#E4D8B7','zerolinecolor':'#D8C9A4','tickfont':{'color':'#514438','size':11},'title_font':{'color':'#353127','size':12}},'hoverlabel':{'bgcolor':'#FFDBB0','bordercolor':'#D8C9A4','font':{'color':'#353127'}}}

with st.sidebar:
    st.markdown('<div class="brand">BENGALURU</div><div class="brand-sub">PROPERTY INTELLIGENCE</div>',unsafe_allow_html=True)
    page=st.radio('WORKSPACE',['Overview','Price estimator','Market insights'])
    st.markdown('<div style="height:18px"></div><div class="surface" style="padding:15px"><div class="eyebrow">MODEL STATUS</div><div style="font-weight:700;margin-top:7px">● &nbsp;Ready to estimate</div><div style="color:#52665A;font-size:11px;margin-top:5px">Bengaluru residential · v1.0</div></div><div class="foot">Estimates are directional and based on historical listings in the supplied dataset.</div>',unsafe_allow_html=True)
try:b=prepare()
except Exception as e:st.error(f'Could not load the market data. Keep Bengaluru_House_Data.csv beside app.py. Details: {e}');st.stop()
d=b['df']
if page=='Overview':
    st.markdown('<div class="eyebrow">BENGALURU · RESIDENTIAL MARKET</div><div class="hero-title">See the market<br>with more clarity.</div><div class="hero-copy">A data-led view of home prices across Bengaluru, with an estimate shaped by area, configuration and neighborhood.</div><div style="height:25px"></div>',unsafe_allow_html=True)
    cards=[('LISTINGS ANALYZED',f"{len(b['raw']):,}",'Original supplied dataset'),('CLEAN MARKET SAMPLE',f'{len(d):,}','After notebook-aligned cleanup'),('MEDIAN ASKING PRICE',lakh(d.price.median()),'Retained listings'),('MODEL R²',f"{b['r2']:.2f}",'Held-out 20% test split')]
    cs=st.columns(4)
    for c,(a,v,n) in zip(cs,cards):c.markdown(f'<div class="surface" style="padding:17px"><div class="metric-label">{a}</div><div class="metric-value">{v}</div><div class="metric-note">{n}</div></div>',unsafe_allow_html=True)
    st.markdown('<div style="height:22px"></div>',unsafe_allow_html=True);left,right=st.columns([1.25,.85],gap='large')
    with left:
        st.markdown('<div class="section-title">Price landscape</div><div class="section-copy">Listing prices in lakh · top 1% omitted for readability</div>',unsafe_allow_html=True)
        h=d[d.price<=d.price.quantile(.99)];f=px.histogram(h,x='price',nbins=42,color_discrete_sequence=[BLUE],labels={'price':'Price (₹ lakh)','count':'Listings'});f.update_layout(**layout(310));f.update_traces(hovertemplate='₹%{x:.1f} lakh<br>%{y} listings<extra></extra>');st.plotly_chart(f,use_container_width=True,config={'displayModeBar':False})
    with right:
        st.markdown('<div class="section-title">Model performance</div><div class="section-copy">Log price · random forest · test set</div>',unsafe_allow_html=True)
        for title,val,note in [('Typical absolute error',lakh(b['mae']),'Mean absolute error'),('Root mean squared error',lakh(b['rmse']),'Penalizes larger misses'),('Explained variation',f"{b['r2']:.1%}",'R² on held-out data')]:st.markdown(f'<div class="surface" style="padding:15px 18px;margin-bottom:10px"><div class="metric-label">{title}</div><div style="font:700 23px Manrope;margin-top:5px">{val}</div><div class="metric-note">{note}</div></div>',unsafe_allow_html=True)
    st.markdown('<div class="foot">Metrics use a reproducible random 80/20 split. Estimates are informational, not a valuation or offer.</div>',unsafe_allow_html=True)
elif page=='Price estimator':
    st.markdown('<div class="eyebrow">PERSONALIZED MARKET ESTIMATE</div><div class="hero-title">Find your home’s<br>place in the market.</div><div class="hero-copy">Set the essentials and explore a model estimate informed by similar listings across Bengaluru.</div><div style="height:24px"></div>',unsafe_allow_html=True)
    area_min=float(d.sqft.min());area_max=float(d.sqft.max())
    area_min_text=f'{area_min:,.0f}' if area_min.is_integer() else f'{area_min:,.1f}'
    area_max_text=f'{area_max:,.0f}' if area_max.is_integer() else f'{area_max:,.1f}'
    a,r=st.columns([1.05,.95],gap='large')
    with a:
        st.markdown('<div class="section-title">Property profile</div><div class="section-copy">A few details help shape the estimate</div>',unsafe_allow_html=True)
        with st.form('estimate'):
            opts=[x for x in b['locations'] if x!='other'];loc=st.selectbox('Neighborhood',opts,index=opts.index('Whitefield') if 'Whitefield' in opts else 0)
            c1,c2=st.columns(2)
            with c1:sqft_text=st.text_input('Built-up area (sq. ft.)',value='1200',help=f'Enter a number from {area_min:,.1f} to {area_max:,.1f}. These limits come from the cleaned dataset.')
            with c2:bed=st.selectbox('Bedrooms',list(range(1,11)),index=1)
            c1,c2=st.columns(2)
            with c1:bath=st.selectbox('Bathrooms',list(range(1,13)),index=min(bed-1,11))
            with c2:bal=st.selectbox('Balconies',list(range(5)),index=1)
            c1,c2=st.columns(2)
            with c1:area=st.selectbox('Property area type',b['areas'])
            with c2:typ=st.selectbox('Configuration',b['types'])
            submitted=st.form_submit_button('Generate price estimate  →',type='primary',use_container_width=True)
        area_error=None;validated_sqft=None
        if submitted:
            try:
                entered=sqft_text.strip().replace(',','')
                if not entered:raise ValueError
                validated_sqft=float(entered)
                if not np.isfinite(validated_sqft):raise ValueError
                if validated_sqft<area_min:area_error=f'Please enter at least {area_min_text} sq. ft.; that is the minimum in the dataset.'
                elif validated_sqft>area_max:area_error=f'Please enter no more than {area_max_text} sq. ft.; that is the maximum in the dataset.'
            except (ValueError,TypeError):
                area_error='Please enter a valid number for built-up area (in square feet).'
            if area_error:st.error(area_error)
    with r:
        if submitted and not area_error:
            st.session_state['estimate_result']={'value':estimate(b,loc,validated_sqft,bed,bath,bal,area,typ),'location':loc,'sqft':validated_sqft,'bed':bed}
        elif not submitted and 'estimate_result' not in st.session_state:
            initial_sqft=float(sqft_text)
            st.session_state['estimate_result']={'value':estimate(b,loc,initial_sqft,bed,bath,bal,area,typ),'location':loc,'sqft':initial_sqft,'bed':bed}
        if area_error:
            st.markdown('<div class="surface"><div class="section-title">Estimate paused</div><div class="section-copy">Correct the built-up area to see a price estimate.</div></div>',unsafe_allow_html=True)
        else:
            out=st.session_state['estimate_result'];value=out['value']
            st.markdown(f'<div class="result-card"><div class="eyebrow">INDICATIVE MARKET ESTIMATE</div><div class="result-number">{lakh(value)}</div><div style="margin-top:18px"><span class="pill">{out["location"]}</span> &nbsp; <span class="pill">{out["sqft"]:,.0f} sq. ft.</span> &nbsp; <span class="pill">{out["bed"]} bed</span></div></div>',unsafe_allow_html=True)
            st.caption(f'Model average test error: about {lakh(b["mae"])} across held-out listings. This is not a range for this home.')
            st.markdown('<div style="height:16px"></div><div class="section-title">Neighborhood context</div><div class="section-copy">Observed listing prices for comparable homes</div>',unsafe_allow_html=True)
            locdata=d[d.location==out['location']];peers=locdata[(locdata.bedrooms==out['bed'])&locdata.sqft.between(out['sqft']*.75,out['sqft']*1.25)]
            if len(peers)<4:peers=locdata[locdata.bedrooms==out['bed']]
            if len(peers)<4:peers=locdata
            median=peers.price.median() if len(peers) else d.price.median();c1,c2=st.columns(2)
            with c1:st.metric('Comparable listings',f'{len(peers):,}')
            with c2:st.metric('Comparable median',lakh(median))
            maxv=max(float(d.price.quantile(.95)),value*1.35);g=go.Figure(go.Indicator(mode='gauge+number',value=value,number={'prefix':'₹','suffix':' L','valueformat':',.1f','font':{'color':'#353127','size':28}},gauge={'axis':{'range':[0,maxv],'tickcolor':'#716B5D','tickfont':{'color':'#52665A'}},'bar':{'color':CYAN,'thickness':.22},'bgcolor':'#FFDBB0','bordercolor':'#E8C69F','steps':[{'range':[0,maxv],'color':'#FFDBB0'}],'threshold':{'line':{'color':BLUE,'width':3},'thickness':.8,'value':median}}));g.update_layout(height=220,margin=dict(l=20,r=20,t=18,b=0),paper_bgcolor='rgba(0,0,0,0)');st.plotly_chart(g,use_container_width=True,config={'displayModeBar':False})
            st.caption('Gauge marker indicates comparable listing median.')
    st.markdown('<div class="foot">Historical listing patterns are not a property inspection or independent valuation. Areas with fewer listings can be less reliable.</div>',unsafe_allow_html=True)
else:
    st.markdown('<div class="eyebrow">EXPLORE THE LISTING DATA</div><div class="hero-title">A closer read on<br>Bengaluru housing.</div><div class="hero-copy">Explore neighborhood patterns and model performance using the supplied listing dataset.</div><div style="height:20px"></div>',unsafe_allow_html=True)
    t1,t2=st.tabs(['Neighborhoods','Model quality'])
    with t1:
        s=d.groupby('location').agg(listings=('price','size'),median=('price','median'),average=('price','mean')).query('listings >= 20').sort_values('median').tail(18).reset_index()
        f=px.bar(s,x='median',y='location',orientation='h',color='median',color_continuous_scale=[[0,'#FFDBB0'],[.55,'#FFCCB8'],[1,'#E8B8A4']],hover_data={'listings':True,'median':':.1f','average':':.1f'},labels={'median':'Median listing price (₹ lakh)','location':'Neighborhood','listings':'Listings','average':'Average (₹ lakh)'});f.update_layout(**layout(550));f.update_layout(coloraxis_showscale=False);st.plotly_chart(f,use_container_width=True,config={'displayModeBar':False});st.caption('Areas with at least 20 retained listings; highest neighborhood medians shown.')
        z=d.copy();z['Area band']=pd.cut(z.sqft,[0,500,1000,1500,2000,3000,np.inf],labels=['<500','500–1k','1k–1.5k','1.5k–2k','2k–3k','3k+']);s2=z.groupby('Area band',observed=False).price.median().dropna().reset_index();f2=px.bar(s2,x='Area band',y='price',color_discrete_sequence=[CYAN],labels={'price':'Median listing price (₹ lakh)'});f2.update_layout(**layout(300));st.plotly_chart(f2,use_container_width=True,config={'displayModeBar':False})
        st.markdown('<div class="section-title">Area and listing price</div><div class="section-copy">A sample of homes in the cleaned dataset · each point is a listing</div>',unsafe_allow_html=True)
        sample=d.sample(min(1100,len(d)),random_state=42)
        fs=px.scatter(sample,x='sqft',y='price',color='bedrooms',opacity=.62,color_continuous_scale=[[0,'#D99072'],[.55,'#E7A187'],[1,'#B9654F']],hover_data={'location':True,'bedrooms':True,'sqft':':,.0f','price':':.1f'},labels={'sqft':'Built-up area (sq. ft.)','price':'Listing price (₹ lakh)','bedrooms':'Bedrooms','location':'Neighborhood'})
        fs.update_layout(**layout(370),coloraxis_colorbar={'tickfont':{'color':'#514438','size':11},'title_font':{'color':'#353127','size':12}});fs.update_traces(marker={'size':7,'line':{'width':0.8,'color':'#8C5D49'}})
        trend_data=d[(d.sqft<=6500)&(d.price<=600)]
        slope,intercept=np.polyfit(trend_data.sqft,trend_data.price,1)
        trend_x=np.linspace(250,6500,80)
        fs.add_trace(go.Scatter(x=trend_x,y=slope*trend_x+intercept,mode='lines',name='Linear regression line',line={'color':'#704638','width':3},hovertemplate='Linear regression line<br>%{x:,.0f} sq. ft.<br>₹%{y:.1f} lakh<extra></extra>'))
        fs.update_xaxes(range=[0,6800]);fs.update_yaxes(range=[0,650])
        st.plotly_chart(fs,use_container_width=True,config={'displayModeBar':False})
        st.caption('Linear regression line is fitted to cleaned listings up to 6,500 sq. ft. and ₹600 lakh; values beyond that range are outside this view.')
    with t2:
        l,r=st.columns([1.15,.85],gap='large')
        with l:
            st.markdown('<div class="section-title">Predicted vs. actual</div><div class="section-copy">Held-out listings · ₹ lakh</div>',unsafe_allow_html=True);n=min(900,len(b['pred']));ix=np.random.default_rng(42).choice(len(b['pred']),n,replace=False);high=float(np.quantile(np.r_[b['actual'],b['pred']],.97));f=go.Figure(go.Scatter(x=b['actual'][ix],y=b['pred'][ix],mode='markers',marker={'color':BLUE,'opacity':.72,'size':6},hovertemplate='Actual ₹%{x:.1f} L<br>Predicted ₹%{y:.1f} L<extra></extra>'));f.add_trace(go.Scatter(x=[0,high],y=[0,high],mode='lines',line={'color':'#FFCCB8','dash':'dash','width':2},name='Perfect estimate'));f.update_layout(**layout(390));f.update_xaxes(title='Actual price',range=[0,high]);f.update_yaxes(title='Predicted price',range=[0,high]);st.plotly_chart(f,use_container_width=True,config={'displayModeBar':False})
        with r:
            st.markdown('<div class="section-title">Held-out performance</div><div class="section-copy">Random 80/20 split · seed 42</div>',unsafe_allow_html=True);st.metric('R²',f"{b['r2']:.3f}",help='Share of held-out price variation explained by the model.');st.metric('Mean absolute error',lakh(b['mae']));st.metric('Root mean squared error',lakh(b['rmse']));st.markdown('<div class="surface" style="padding:15px;margin-top:14px"><div class="metric-label">MODEL</div><div style="font-weight:700;margin-top:7px">Random forest · log-price target</div><div class="metric-note">180 trees · depth 20 · minimum leaf size 2</div></div>',unsafe_allow_html=True)
        st.markdown('<div class="foot">Metrics are recalculated from the supplied data and displayed training split. They are not copied from notebook experiments.</div>',unsafe_allow_html=True)
















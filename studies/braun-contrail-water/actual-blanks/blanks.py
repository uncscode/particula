# %% Reanalysis of local off-plume passage contrasts on the same raster as FT5.
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

ROOT = Path(__file__).resolve().parent
TR = ROOT.parent/'tracer'
GAS=('ice_cm3','n2o_ppb','co2_ppm')
NAMES=GAS+('water_ppm',)
ORANGE=861
EVENTS=[(537,586),(861,917),(1092,1198)]
TEMPLATE=dict(left=(-22,-14),plume=(0,56),right=(61,81))
SCREENS={'strict':(2.5,4.,2.,.8,5.),'lower visibility':(2.5,4.,2.,.5,10.),
         '8 ppbv':(2.5,8.,2.,.8,5.)}

def load_data():
    web=pd.read_csv(TR/'figure7-digitized.csv')
    native=pd.read_csv(TR/'figure7-native-digitized.csv')
    return {'web':web,'PDF':native}

def bracket(t,start):
    return {k:(t>=start+v[0])&(t<=start+v[1]) for k,v in TEMPLATE.items()}

def screen(df,screen):
    t=df.iloc[:,0].to_numpy()
    am=bracket(t,ORANGE)
    mask=am['left']|am['right']
    refs={c:np.nanmedian(df[c][mask]) for c in GAS}
    limits={c:refs[c]+v for c,v in zip(GAS,SCREENS[screen][:3])}
    min_visible,max_gap=SCREENS[screen][-2:]
    arrays={c:df[c].to_numpy() for c in NAMES}
    rows=[]
    for start in range(int(np.ceil(t.min()+22)),int(np.floor(t.max()-81))+1):
        a=start-22;b=start+81
        if any(a<=end and b>=beg for beg,end in EVENTS):continue
        use=(t>=a)&(t<=b)
        ok=True
        for col in NAMES:
            arr=arrays[col][use]; ts=t[use][np.isfinite(arr)]
            if not len(ts) or len(ts)<(min_visible if col!='water_ppm' else .8)*len(arr):
                ok=False;break
            if np.max(np.diff(np.r_[a,ts,b]))>max_gap or (col in limits and np.nanmax(arr)>limits[col]):
                ok=False;break
        if ok:rows.append(start)
    return rows,refs

def pack(candidates,reverse=False):
    ordered=sorted(candidates,reverse=reverse);chosen=[]
    for i in ordered:
        if not chosen or abs(i-chosen[-1])>103:
            chosen.append(i)
    return sorted(chosen)

def contrast(df,start,mode='center',shift=0):
    t=df.iloc[:,0].to_numpy()
    start+=shift
    mask=bracket(t,start)
    times=np.linspace(start,start+56,225)
    col='water_ppm'
    obs=df[col+{'center':'','low':'_lo','high':'_hi'}[mode]].to_numpy()
    bg=df[col+{'center':'','low':'_hi','high':'_lo'}[mode]].to_numpy()
    v=np.interp(times,t[np.isfinite(obs)],obs[np.isfinite(obs)])
    left=np.nanmedian(bg[mask['left']]);right=np.nanmedian(bg[mask['right']])
    base=np.interp(times,[start-18,start+71],[left,right])
    mean=trapezoid(v,times)/56
    return dict(linear_ppm=trapezoid(v-base,times)/56,pass_ppm=mean,left_ppm=left,right_ppm=right,
                left_only_ppm=mean-left,right_only_ppm=mean-right)

def corr(df,start):
    # Correlation of adjacent printed points, after removing a fitted within-
    # passage linear drift. Descriptive only; these are pixels, not raw samples.
    ts=df.iloc[:,0].to_numpy();mask=bracket(ts,start)['plume']
    v=df.water_ppm[mask].to_numpy();t=ts[mask];finite=np.isfinite(v)
    fit=np.polyfit(t[finite]-start,v[finite],1)
    d=v-np.polyval(fit,t-start)
    def lag(k):
        valid=np.isfinite(d[k:])&np.isfinite(d[:-k])
        return np.corrcoef(d[k:][valid],d[:-k][valid])[0,1]
    return lag(1),lag(6)

def main():
    data=load_data()
    diagnostics=[];results=[];flights=[];conditions=[]
    all_starts={ORANGE}
    for df in data.values():
        for screen_name in SCREENS:
            rows,_=screen(df,screen_name)
            for eligible in (rows,[x for x in rows if abs(x-ORANGE)<=300]):
                for reverse in (True,False):
                    all_starts.update(pack(eligible,reverse))
    for raster,df in data.items():
        t=df.iloc[:,0].to_numpy()
        for screen_name in SCREENS:
            candidates,refs=screen(df,screen_name)
            for zone in ['local','full']:
                elig=[x for x in candidates if zone=='full' or abs(x-ORANGE)<=300]
                for reverse in [False,True]:
                    chosen=pack(elig,reverse)
                    diagnostics.append(dict(raster=raster,screen=screen_name,zone=zone,order='latest' if reverse else 'earliest',
                     placings=len(elig),disjoint=len(chosen),selected=','.join(map(str,chosen)),**refs))
                # One row per possible start only for the strict screen.
                if screen_name=='strict':
                    for x in elig:
                        flights.append(dict(raster=raster,zone=zone,start=x,**contrast(df,x)))
        for x in range(int(np.ceil(t.min()+22)),int(np.floor(t.max()-81))+1):
            if x not in all_starts and x!=ORANGE:continue
            m=bracket(t,x)
            zone=(t>=x-22)&(t<=x+81)
            conditions.append(dict(raster=raster,start=x,
                 **{f'{col}_mean':df[col][m['plume']].mean() for col in ['ambient_rhi_pct','temperature_K']},
                 **{f'{col}_max':df[col][zone].max() for col in GAS},
                 **{f'{col}_coverage':df[col][zone].notna().mean() for col in NAMES}))
            for shift in [-2,0,2]:
                for mode in ['center','low','high']:
                    one,six=corr(df,x+shift)
                    results.append(dict(raster=raster,start=x,shift=shift,stroke=mode,
                      rho_1pixel=one,rho_6pixels=six,**contrast(df,x,mode,shift)))
    pd.DataFrame(conditions).to_csv(ROOT/'conditions.csv',index=False,float_format='%.6f')
    pd.DataFrame(diagnostics).to_csv(ROOT/'screen.csv',index=False)
    pd.DataFrame(results).to_csv(ROOT/'contrasts.csv',index=False,float_format='%.6f')
    pd.DataFrame(flights).to_csv(ROOT/'placements.csv',index=False,float_format='%.6f')

if __name__=='__main__':
    main()

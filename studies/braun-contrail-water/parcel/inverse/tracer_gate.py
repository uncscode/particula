# %% Conditional comparison with Fig. 7 passage mean N2O and nearby S1 shapes.
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.optimize import linprog

from fit import get_bank,make_ops
from envelope import ordered
from response import OBS,ROOT,ICE

def gas_band(frame):
    windows={'orange':(861,917,839,847,922,942),'blue':(537,586,522,535,591,609),
             'green':(1092,1198,1061,1084,1204,1219)}
    ts=frame.iloc[:,0].to_numpy()
    results=[]
    for color,(a,b,l0,l1,r0,r1) in windows.items():
        for shift in (-2.,0.,2.):
            t=np.linspace(a+shift,b+shift,(b-a)*4+1)
            for stroke,opposite in [('_lo','_hi'),('',''),('_hi','_lo')]:
                v=frame['n2o_ppb'+stroke].to_numpy()
                valid=np.isfinite(v);signal=np.interp(t,ts[valid],v[valid])
                bg=frame['n2o_ppb'+opposite]
                left=np.nanmedian(bg[(ts>=l0)&(ts<=l1)]);right=np.nanmedian(bg[(ts>=r0)&(ts<=r1)])
                for mode,base in [('left',left),('right',right),('linear',np.interp(t,[(l0+l1)/2,(r0+r1)/2],[left,right]))]:
                    results.append(dict(spectrum=color,shift=shift,stroke=stroke or 'center',background=mode,
                               N2O_ppbv=trapezoid(signal-base,t)/(b-a)))
    return pd.DataFrame(results)

def feasible(op,gas,band,tol,cap,free_gain):
    # Positive source-weighted mixtures; full-raster gas signal applies only
    # under the proposed temporal transfer.
    n=len(op);nb=20;obs=OBS['orange'];p=obs['fraction']
    N=op[:,:nb].sum(1);ind=obs['index']/1e15
    A=[];b=[]
    def add(q,offset=0,rhs=0):
        A.append(np.r_[q,offset,np.zeros(nb)]);b.append(rhs)
    add(np.reciprocal(gas),rhs=1/band[0]);add(-np.reciprocal(gas),rhs=-1/band[1])
    if cap:add(op[:,-1]*ICE*1e15,rhs=8.938)
    add(op[:,-4]-(obs['ED']+tol)*op[:,-5]);add((obs['ED']-tol)*op[:,-5]-op[:,-4])
    for j in range(nb):
        for sign in (1,-1):
            add(sign*(op[:,j]-p[j]*N));A[-1][n+1+j]=-1.
    add(-.2*N);A[-1][n+1:]=1.
    eq=np.array([np.r_[np.ones(n),0,np.zeros(nb)],np.r_[N,-ind,np.zeros(nb)]])
    res=linprog(np.r_[np.zeros(n),-1,np.zeros(nb)],A_ub=A,b_ub=b,A_eq=eq,b_eq=[1,0],
              bounds=[(0,None)]*n+[(.5,1.) if free_gain else (1.,1.)]+[(0,None)]*nb,
              method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not res.success:return dict(feasible=False)
    w=res.x[:n];v=w@op
    return dict(feasible=True,gain=1/res.x[n],ice_kg_kg=v[-1]*ICE*1e15,mixed_N2O_ppbv=1/(w@(1/gas)),
          D32_um=v[-4]/v[-5],TV=np.abs(v[:20]/v[:20].sum()-p).sum()/2)

def main():
    bands=gas_band(pd.read_csv(ROOT.parent.parent/'tracer/figure7-digitized.csv'))
    bands.to_csv(ROOT/'tracer-graphical.csv',index=False,float_format='%.9g')
    st=bands.groupby('spectrum').N2O_ppbv.agg(['min','max'])
    band=st.loc['orange'].to_numpy();checks=[];shapes=[]
    for tag in ('bank','fine','humidity','history'):
        m,raw=get_bank(tag);op=make_ops(raw,1.,.04)
        if tag in ('bank','fine'):
            branch='final' if tag=='bank' else 'fine'; mix=pd.read_csv(ROOT/branch/'central-mixes.csv')
            for (family,color,response),g in mix.groupby(['family','spectrum','response']):
                vals=raw['tracer_excess_ppbv'][g.template_row.to_numpy(int)]
                gas=1/(g.source_fraction.to_numpy()@(1/vals))
                checks.append(dict(bank=tag,family=family,spectrum=color,response=response,predicted_ppbv=gas,
                       min_measured_ppbv=st.loc[color,'min'],max_measured_ppbv=st.loc[color,'max']))
        for families in [[f] for f in m.family.unique()]+[list(m.family.unique())]:
            idx=m.index[(m.spectrum=='orange')&m.family.isin(families)].to_numpy(int)
            for cap in (True,False):
                for tol in (.05,.3):
                    for gain in (True,False):
                        result=feasible(op[idx],raw['tracer_excess_ppbv'][idx],band,tol,cap,gain)
                        shapes.append(dict(bank=tag,family='+'.join(families),mass_capped=cap,
                                ED_tolerance_um=tol,gain_fitted=gain,**result))
    pd.DataFrame(checks).to_csv(ROOT/'tracer-fits.csv',index=False,float_format='%.10g')
    pd.DataFrame(shapes).to_csv(ROOT/'tracer-feasibility.csv',index=False,float_format='%.10g')
if __name__=='__main__':
    main()

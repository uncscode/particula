# %% Source-only independent check against the *model* in published Figure 9c.
from pathlib import Path
import json
import numpy as np
import pandas as pd
from run import HERE,build,run

measured=pd.read_csv(HERE.parent/'figure9c-reference.csv')
def features(x,y):
    peak=int(np.argmax(y))
    down=np.flatnonzero((y[1:]<1)&(y[:-1]>=1)&(x[:-1]>=x[peak]))
    k=down[0] if len(down) else None
    return (x[peak],y[peak]*100, np.nan if k is None else x[k]+(1-y[k])*(x[k+1]-x[k])/(y[k+1]-y[k]))

def main():
    # Clock and registration as in the main bank. Densely sample first metres,
    # compare terminal RHw at each position with the reported model diagnostic.
    x=np.r_[0.,np.geomspace(.005,70,150)]
    cases=[]
    for exT,rhw in [(321.,.365),(313.15,.60),(328.15,.30)]:
        for n,alpha,label in [(1.,1,'quasi-passive'),(3.1e6,1,'low measured floor'),(1e7,1,'sparse'),(1e8,1,'dense'),(1e7,.35,'coarse'),(1e7,.1,'slower uptake'),(3.1e6,.1,'lower seed and uptake'),(3.1e6,.035,'slowest challenge')]:
            base=build('orange','coarse' if label=='coarse' else 'sparse')
            for xval in x:
                cases.append(dict(base, seed_cm3=n,alpha=alpha,outlet_K=exT,outlet_RHw=rhw,
                               distance_m=xval,age_s=max(1.e-12,xval)/100.,challenge=label))
    full,_,stats=run(pd.DataFrame(cases),64,1024,'cuda')
    curves=full[['challenge','outlet_K','outlet_RHw','distance_m','RHw','ice_kg','liquid_kg','water_vapor_kg','temperature_K']]
    curves.to_csv(HERE/'benchmark-tracks.csv',index=False,float_format='%.9g')
    result=[]
    for (name,t,rh),g in curves.groupby(['challenge','outlet_K','outlet_RHw']):
        xp,yp,down=features(g.distance_m.values,g.RHw.values)
        result.append(dict(source='independent parcel',challenge=name,outlet_K=t,outlet_RHw=rh,peak_at_m=xp,peak_rhw_percent=yp,downcross_m=down))
    for name,g in measured.groupby('case'):
        xp,yp,down=features(g.x_m.values,g.RHw_pct.values/100)
        result.append(dict(source='Fig 9c digitization',challenge=name,peak_at_m=xp,peak_rhw_percent=yp,downcross_m=down))
    df=pd.DataFrame(result);df.to_csv(HERE/'benchmark.csv',index=False,float_format='%.9g')
    (HERE/'benchmark.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(df.to_string(index=False))
if __name__=='__main__': main()

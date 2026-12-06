"""Apply every constraint of the three example fits to exhaust-sized alternatives."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq

P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'inverse'))
from fit import target
from witnesses import templates, solve
from terminal import fields,summary
from response import EDGES
m,op=templates(['fine','humidity','history']); ix=np.flatnonzero(m.spectrum=='orange'); f=m.iloc[ix]; op=op[ix]
volume,moles,water,humidity=fields(f)
source=pd.read_csv(P/'inverse'/'gas-witnesses.csv').query('gate=="joint temperature accuracy" and witness=="low"')
rows=[]; members=[]
for r in source.itertuples():
    vap=water+r.added_engine_ppmv
    gates=[(f.ambient_rhi.to_numpy()*100,volume,r.ambient_RHi_target-1,r.ambient_RHi_target+1),
        (vap,moles,r.Waran_lo,r.Waran_hi),(f.temperature_K.to_numpy(),volume,r.T_graph_lo-1,r.T_graph_hi+1),
        (humidity*vap/water,volume,r.inplume_RHi_lo,r.inplume_RHi_hi)]
    common=dict(m=f,op=op,color='orange',gas=r.observed_N2O_ppbv,d_tol=0.,ceiling=8.938,extra_bands=gates)
    def populated(gain,px=0):
        z=solve(**common,ice_gain=gain,p_override=target(px))
        if z is None:raise ValueError('Missing feasible solution')
        return z
    cross=brentq(lambda gain: populated(gain)[2]['total_variation']-r.allowed_TV,1,1.2,xtol=1e-8)
    for key,gain,pixel in [('nominal',1.,0),('threshold',cross,0),('two-pixel reading',1.,-2)]:
        w,vec,v=populated(gain,pixel)
        env=summary(w,f)
        rows.append(dict(engine_add_ppmv=r.added_engine_ppmv,case=key,ice_gain=gain,
            total_ice_kg_kg=v['total_physical_ice_kg_kg'],TV=v['total_variation'],
            D32_um=v['D32_um'],apparent_index=v['predicted_index'],allowed_TV=r.allowed_TV,
            tracer_ppbv=1/(w@(1/f.tracer_excess_ppbv.to_numpy())),mean_T_K=env['volume_mean_T_K'],
            corrected_vapor_ppmv=(w@(moles*vap))/(w@moles),corrected_RHi_pct=(w@(volume*humidity*vap/water))/(w@volume)))
        for index in np.flatnonzero(w>1e-9):
            a=f.iloc[index];members.append(dict(engine_add_ppmv=r.added_engine_ppmv,case=key,ice_gain=gain,
                  bank=a.bank,template_id=a.template_id,source_fraction=w[index]))
pd.DataFrame(rows).to_csv(P/'joint-closure.csv',index=False,float_format='%.10g')
pd.DataFrame(members).to_csv(P/'joint-closure-members.csv',index=False,float_format='%.10g')
print(pd.DataFrame(rows).to_string(index=False))

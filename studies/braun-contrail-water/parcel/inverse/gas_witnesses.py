# %% Exact tracer-conditioned optical populations with independent humidity and vapor gates.
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from witnesses import templates,solve
from terminal import fields,summary,P
from response import ROOT,OBS,EDGES
from fit import get_bank

def graphic(frame,col):
    times=frame.iloc[:,0].to_numpy();means=[]
    for dt in (-2.,0.,2.):
        t=np.linspace(861+dt,917+dt,225)
        for suffix in ('','_lo','_hi'):
            a=frame[col+suffix].to_numpy();valid=np.isfinite(a)
            y=np.interp(t,times[valid],a[valid])
            means.append(trapezoid(y,t)/56)
    return min(means),max(means)

def main():
    m,op=templates(['fine','humidity','history']);ix=np.flatnonzero(m.spectrum=='orange')
    f=m.iloc[ix];op=op[ix];v,n,wat,rhi=fields(f)
    trace=pd.read_csv(ROOT.parent.parent/'tracer/figure7-digitized.csv')
    amb=trace.loc[trace.iloc[:,0].between(861,917),'ambient_rhi_pct'].mean()
    W_bounds=graphic(trace,'water_ppm');T_bounds=graphic(trace,'temperature_K');I_bounds=graphic(trace,'rhi_pct')
    # Use both retained figure rasters' absolute orange means (same engine/pass).
    b=pd.read_csv(ROOT.parent.parent/'actual-blanks/contrasts.csv');b=b[b.start==861]
    W_bounds=(min(W_bounds[0],b.pass_ppm.min()),max(W_bounds[1],b.pass_ppm.max()))
    gas=pd.read_csv(ROOT/'tracer-graphical.csv').query("spectrum=='orange' and shift==0 and stroke=='center' and background=='linear'").N2O_ppbv.iloc[0]
    rows=[];channels=[];members=[]
    for add in [0.,4.12203]:
        corrected=wat+add;I=rhi*corrected/wat
        for mode in ['Waran and ambient','joint graphic','joint temperature accuracy']:
            gates=[(f.ambient_rhi.to_numpy()*100,v,amb-1,amb+1),(corrected,n,*W_bounds)]
            if mode!='Waran and ambient':
                width=1. if mode=='joint temperature accuracy' else 0.
                gates.extend([(f.temperature_K.to_numpy(),v,T_bounds[0]-width,T_bounds[1]+width),
                              (I,v,*I_bounds)])
            kw=dict(m=f,op=op,color='orange',gas=gas,d_tol=0.,extra_bands=gates)
            best=solve(**kw)
            base=dict(gate=mode,added_engine_ppmv=add,observed_N2O_ppbv=gas,
                  ambient_RHi_target=amb,Waran_lo=W_bounds[0],Waran_hi=W_bounds[1],
                  inplume_RHi_lo=I_bounds[0],inplume_RHi_hi=I_bounds[1],T_graph_lo=T_bounds[0],T_graph_hi=T_bounds[1])
            if not best or best[2]['total_variation']>.10:
                rows.append(dict(**base,witness='infeasible',match=False));continue
            cap=min(.10,best[2]['total_variation']+.01)
            ends=[solve(**kw,goal=goal,tv_cap=cap) for goal in ('min_mass','max_mass')]
            for position,case in [(0,'low'),(.5,'middle'),(1,'high')]:
                mass=(1-position)*ends[0][2]['total_physical_ice_kg_kg']+position*ends[1][2]['total_physical_ice_kg_kg']
                z=solve(**kw,pinned_mass=mass)
                if z is None and position in (0,1):z=ends[int(position)]
                if z is None:raise RuntimeError('Missing feasible middle mass')
                w,vec,vals=z;terminal=summary(w,f)
                terminal['corrected_vapor_ppmv']=(w@(n*corrected))/(w@n)
                terminal['corrected_terminal_RHi_pct']=(w@(v*I))/(w@v)
                rows.append(dict(**base,witness=case,match=True,best_TV=best[2]['total_variation'],allowed_TV=cap,**vals,**terminal))
                id=dict(gate=mode,added_engine_ppmv=add,witness=case)
                for j in np.flatnonzero(w>1e-9):
                    rr=f.iloc[j]
                    members.append(dict(**id,bank=rr.bank,template_id=rr.template_id,source_fraction=w[j],
                        volume_fraction=w[j]*v[j]/(w@v),family=rr.family,
                        early_RHi_pct=100*rr.early_rhi,final_ambient_RHi_pct=100*rr.ambient_rhi,
                        switch_fraction=rr.switch_fraction,dilution_scale=rr.dilution_scale,
                        age_s=rr.age_s,core_length_m=rr.core_length_m,ambient_K=rr.ambient_K))
                for j in range(20):
                    channels.append(dict(**id,lower_um=EDGES[j],upper_um=EDGES[j+1],observed_fraction=OBS['orange']['fraction'][j],
                        modeled_fraction=vec[j]/vec[:20].sum(),modeled_count_per_kg=vec[j]*1e15))
    for name,data in [('gas-witnesses',rows),('gas-members',members),('gas-channels',channels)]:
        pd.DataFrame(data).to_csv(ROOT/(name+'.csv'),index=False,float_format='%.11g')
if __name__=='__main__':
    main()

# %% Terminal gas consistency and independent humidity constraints on the three mixtures.
from pathlib import Path
import numpy as np
import pandas as pd

from witnesses import templates,solve
from response import ROOT

R=8.314462618
P=40000.
WATER_MOLAR=.01801528

def fields(frame):
    v=frame.parcel_volume_m3.to_numpy(); t=frame.temperature_K.to_numpy()
    total=P*v/(R*t)
    vapor=frame.water_vapor_kg.to_numpy()/WATER_MOLAR
    ppm=vapor/total*1e6
    sat=np.exp(9.550426-5723.265/t+3.53068*np.log(t)-.00728332*t)
    rhi=P*ppm*1e-6/sat*100
    return v,total,ppm,rhi

def summary(w,frame):
    v,n,ppm,rhi=fields(frame)
    return dict(mixed_vapor_ppmv=(w@(n*ppm))/(w@n),volume_mean_vapor_ppmv=(w@(v*ppm))/(w@v),
        volume_mean_terminal_RHi_pct=(w@(v*rhi))/(w@v),volume_mean_T_K=(w@(v*frame.temperature_K))/(w@v),
        volume_mean_final_ambient_RHi_pct=(w@(100.*v*frame.ambient_rhi))/(w@v),
        volume_mean_first_ambient_RHi_pct=(w@(100.*v*frame.early_rhi))/(w@v))

def main():
    meta,op=templates(['fine','humidity','history'])
    df=meta.set_index(['bank','template_id'],drop=False)
    members=pd.read_csv(ROOT/'witness-members.csv')
    rows=[]
    for (color,gas,key),g in members.groupby(['spectrum','gas','witness']):
        aligned=df.loc[pd.MultiIndex.from_frame(g[['bank','template_id']])]
        w=g.source_fraction.to_numpy();w/=w.sum()
        rows.append(dict(spectrum=color,gas=gas,witness=key,**summary(w,aligned)))
    pd.DataFrame(rows).to_csv(ROOT/'terminal-gas.csv',index=False,float_format='%.11g')
    i=np.flatnonzero(meta.spectrum=='orange');f=meta.iloc[i];one=op[i]
    v,n,ppm,rhi=fields(f)
    trace=pd.read_csv(ROOT.parent.parent/'tracer/figure7-digitized.csv')
    t=trace.iloc[:,0].to_numpy();inside=(t>=861)&(t<=917)
    ambient=trace.loc[inside,'ambient_rhi_pct'].mean()
    br=pd.read_csv(ROOT.parent.parent/'actual-blanks/contrasts.csv')
    b=br[br.start==861];vaporband=(b.pass_ppm.min(),b.pass_ppm.max())
    gas=pd.read_csv(ROOT/'tracer-graphical.csv').query("spectrum=='orange' and shift==0 and stroke=='center' and background=='linear'").N2O_ppbv.iloc[0]
    result=[];members_out=[]
    for name,band in [('free',(0,200)),('CR2 9 percent',(ambient*.91,ambient*1.09)),
                      ('within 1 percentage point',(ambient-1,ambient+1))]:
        for match_vapor in [False,True]:
            gates=[(100*f.ambient_rhi.to_numpy(),v,*band)]
            if match_vapor:gates.append((ppm,n,*vaporband))
            kw=dict(m=f,op=one,color='orange',gas=gas,d_tol=0.,extra_bands=gates)
            best=solve(**kw)
            if not best:continue
            allowed=min(.10,best[2]['total_variation']+.01)
            for label,opt in [('best',None),('low','min_mass'),('high','max_mass')]:
                z=best if opt is None else solve(**kw,goal=opt,tv_cap=allowed)
                if not z:
                    result.append(dict(RH_gate=name,match_Waran_graph=match_vapor,case=label,feasible=False));continue
                w,vec,val=z
                if name=='within 1 percentage point' and match_vapor:
                    for j in np.flatnonzero(w>1e-9):
                        row=f.iloc[j]
                        members_out.append(dict(case=label,bank=row.bank,template_id=row.template_id,
                             source_fraction=w[j],family=row.family,final_RHi_pct=100*row.ambient_rhi,
                             initial_RHi_pct=100*row.early_rhi,switch_fraction=row.switch_fraction,
                             dilution_scale=row.dilution_scale,age_s=row.age_s))
                result.append(dict(RH_gate=name,match_Waran_graph=match_vapor,case=label,feasible=True,
                    reported_RHi_pct=ambient,lower_input_RHi_pct=band[0],upper_input_RHi_pct=band[1],
                    graph_water_lo_ppmv=vaporband[0],graph_water_hi_ppmv=vaporband[1],TV=val['total_variation'],
                    support=val['support'],mass=val['total_physical_ice_kg_kg'],D32_um=val['D32_um'],
                    **summary(w,f)))
    pd.DataFrame(members_out).to_csv(ROOT/'terminal-members.csv',index=False,float_format='%.11g')
    pd.DataFrame(result).to_csv(ROOT/'terminal-gates.csv',index=False,float_format='%.11g')
if __name__=='__main__':
    main()

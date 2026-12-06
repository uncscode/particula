# %% Construct reproducible, nonnegative mixtures of whole evolved source parcels.
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from fit import COLORS,get_bank,make_ops
from response import OBS,ROOT,EDGES,ICE,BROAD,metrics

def templates(tags,scale=1.,sigma=.04):
    frames=[];matrices=[]
    for tag in tags:
        m,raw=get_bank(tag)
        m=m.copy();m['bank']=tag; m['row_within_bank']=np.arange(len(m))
        if 'switch_fraction' not in m: m['switch_fraction']=0.
        if 'early_rhi' not in m:m['early_rhi']=m.ambient_rhi
        if 'core_length_m' not in m:m['core_length_m']=0.
        frames.append(m);matrices.append(make_ops(raw,scale,sigma))
    return pd.concat(frames,ignore_index=True),np.vstack(matrices)

def solve(m,op,color,gas,d_tol,goal='tv',tv_cap=None,pinned_mass=None,ceiling=None,ice_gain=1.,p_override=None,extra_bands=()):
    p=OBS[color]['fraction'] if p_override is None else p_override
    index=OBS[color]['index']/(ice_gain*1e15);ed=OBS[color]['ED']
    nb=len(p);n=len(m);h=op[:,:nb];N=h.sum(1);M=op[:,-1]*ICE*1e15
    rows=[];rhs=[];equality=[];target=[]
    def pad(v):return np.r_[v,np.zeros(nb)]
    def add(v,y=0):
        rows.append(pad(v));rhs.append(y)
    def equal(v,y):
        equality.append(pad(v));target.append(y)
    equal(np.ones(n),1.);equal(N,index)
    for values,measure,lo,hi in extra_bands:
        scaled=np.asarray(measure)/np.mean(measure)
        add(scaled*(values-hi));add(scaled*(lo-values))
    if gas is not None:
        inverse_gas=1/m.tracer_excess_ppbv.to_numpy()
        if isinstance(gas,tuple):
            add(inverse_gas,1/gas[0]);add(-inverse_gas,-1/gas[1])
        else:equal(inverse_gas,1/gas)
    if d_tol==0:equal(op[:,-4]-ed*op[:,-5],0.)
    else:
        add(op[:,-4]-(ed+d_tol)*op[:,-5])
        add((ed-d_tol)*op[:,-5]-op[:,-4])
    if pinned_mass is not None:equal(M,pinned_mass)
    if ceiling is not None:add(M,ceiling)
    # Dimensionless slack is the channel fraction discrepancy. Scale rows
    # to avoid granting an instrumented fine bin a large absolute residual.
    for j in range(nb):
        for sign in (1.,-1.):
            add(sign*h[:,j]/index,sign*p[j]);rows[-1][n+j]=-1.
    if tv_cap is not None:
        rows.append(np.r_[np.zeros(n),np.full(nb,.5)]);rhs.append(tv_cap)
    obj={'tv':np.r_[np.zeros(n),np.full(nb,.5)],'min_mass':pad(M),'max_mass':pad(-M)}[goal]
    result=linprog(obj,A_ub=rows,b_ub=rhs,A_eq=equality,b_eq=target,bounds=(0,None),
              method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not result.success:return None
    w=result.x[:n]
    if min(w)<-1e-8 or abs(sum(w)-1)>1e-7:raise ValueError('Invalid mixture')
    w=np.maximum(w,0.);w/=w.sum()
    vec=w@op;vals=metrics(vec,dict(OBS[color],fraction=p),ice_gain)
    vals['gas_mixed_ppbv']=1/(w@(1/m.tracer_excess_ppbv.to_numpy()))
    vals['support']=np.count_nonzero(w>1e-7)
    vals['fraction_below_1p1']=vec[:BROAD].sum()/vec[:nb].sum()
    vals['mean_age_s']=w@m.age_s
    vals['mean_chase_RHi_pct']=100*(w@m.ambient_rhi)
    vals['mean_first_RHi_pct']=100*(w@m.early_rhi)
    return w,vec,vals

def main():
    m,op=templates(['fine','humidity','history'])
    trac=pd.read_csv(ROOT/'tracer-graphical.csv')
    centers=trac.query("shift==0 and stroke=='center' and background=='linear'").set_index('spectrum').N2O_ppbv
    graphical=trac.groupby('spectrum').N2O_ppbv.agg(['min','max'])
    outputs=[];hist=[];members=[];fail=[]
    for c in COLORS:
        ix=np.flatnonzero(m.spectrum==c);frame=m.iloc[ix];one=op[ix]
        for mode,gas in [('central passage',float(centers[c])),('passage band',tuple(graphical.loc[c])),
                         ('unconstrained',None)]:
            for dt in [0.,.05,.3]:
                res=solve(frame,one,c,gas,dt)
                fail.append(dict(spectrum=c,gas=mode,D32_tolerance_um=dt,minimal_TV=None if res is None else res[2]['total_variation']))
                if res is not None and res[2]['total_variation']<=.1:
                    break
            else:continue
            best=res[2]['total_variation']
            # Make extremes comparable by allowing at most an additional
            # one percentage point of number redistribution above the best.
            cap=min(.10,best+.01)
            def store(label,res):
                w,v,vals=res
                id=dict(spectrum=c,gas=mode,D32_tolerance_um=dt,witness=label)
                outputs.append(dict(**id,allowed_TV=cap,**vals))
                for j,(lo,hi) in enumerate(zip(EDGES[:-1],EDGES[1:])):
                    hist.append(dict(**id,lower_um=lo,upper_um=hi,predicted_index=v[j]*1e15,
                         predicted_fraction=v[j]/v[:20].sum(),observed_fraction=OBS[c]['fraction'][j]))
                for j in np.flatnonzero(w>1e-9):
                    row=frame.iloc[j]
                    members.append(dict(**id,source_fraction=w[j],bank=row.bank,template_id=row.template_id,
                          family=row.family,seed_cm3=row.seed_cm3,median_dry_nm=row.median_dry_nm,alpha=row.alpha,
                          kappa=row.kappa,air_K=row.ambient_K,final_ambient_RHi_pct=100*row.ambient_rhi,
                          early_RHi_pct=100*row.early_rhi,switch_fraction=row.switch_fraction,
                          core_length_m=row.core_length_m,dilution_scale=row.dilution_scale,age_s=row.age_s,
                          template_ice_kg_kg=row.ice_kg,template_tracer_ppbv=row.tracer_excess_ppbv))
            store('best shape',res)
            if c!='orange':continue
            end=[solve(frame,one,c,gas,dt,g,cap) for g in ('min_mass','max_mass')]
            if any(z is None for z in end):raise ValueError('Missing mass extrema')
            for xi,desc in zip([0.,.5,1.],['low mass','middle mass','high mass']):
                mass=(1-xi)*end[0][2]['total_physical_ice_kg_kg']+xi*end[1][2]['total_physical_ice_kg_kg']
                sol=solve(frame,one,c,gas,dt,pinned_mass=mass)
                if sol is None:
                    # At numerical extremal boundaries retain the verified LP.
                    if xi in (0.,1.):sol=end[int(xi)]
                    else:raise ValueError('Missing middle mass')
                store(desc,sol)
    for k,records in [('witnesses',outputs),('witness-members',members),('witness-channels',hist),('witness-search',fail)]:
        pd.DataFrame(records).to_csv(ROOT/(k+'.csv'),index=False,float_format='%.11g')
if __name__=='__main__':
    main()

"""Reintegrate physical support on CUDA, then refit the common middle pulse and histogram."""
from pathlib import Path
import json
import sys
import argparse
import subprocess

import numpy as np
import pandas as pd
from refit import HERE,EDGES,BROAD,TARGET,INDEX,Operator,Fit,metric,gates
from optical_operator import forward

PHYS=HERE.parents[1]/"parcel/physics"
sys.path.insert(0,str(PHYS))
from run import run,KEYS
from terminal import summary

def inputs(full):
    keys=['bank','template_id']
    saved=HERE/'refined-inputs.csv'
    if saved.exists() and not full:
        return pd.read_csv(saved)
    members=(pd.concat([pd.read_csv(p,usecols=keys) for p in sorted(HERE.glob('refit*members.csv'))])
             .drop_duplicates().sort_values(keys))
    frames=[]
    for tag in ['fine','humidity','history']:
        f=pd.read_csv(PHYS/f'{tag}.csv').query("spectrum=='orange'").copy()
        f['bank']=tag
        if 'early_rhi' not in f:f['early_rhi'],f['switch_fraction'],f['core_length_m']=f.ambient_rhi,0.,0.
        if not full:f=f.merge(members,on=keys,how='inner',validate='one_to_one')
        frames.append(f[keys+['family']+KEYS])
    return pd.concat(frames,ignore_index=True)

def detector(raw):
    d,n=raw['ice_diameter_um'],raw['ice_count_per_kg']/1e15
    op=Operator('water',[(d,n)],resolution=.0002)
    x=op.project(subdivisions=256,native_moments=True)
    # No signal-lookup interpolation for channel/split constraints: direct
    # cohort-by-cohort angular-response and log-amplitude CDF.
    direct=forward(d,n,op.grid,op.sig,op.thresh)
    hist=np.zeros_like(x[:,:20])
    for j,parent in enumerate(op.parents):hist[:,parent]+=direct[:,j+1]
    x[:,:20]=hist
    mid=np.sqrt(op.edges[:-1]*op.edges[1:])
    for j,cut in enumerate((1.5,2.)):
        x[:,22+j]=direct[:,1:-1][:,(op.parents==BROAD)&(mid>=cut)].sum(1)
    x[:,24:]=direct[:,[0,-1]]
    return x

def main(full):
    params=inputs(full);rows=[];parts=[];stats=[]
    for i in range(0,len(params),256):
        batch=params.iloc[i:i+256].reset_index(drop=True)
        refined,raw,s=run(batch[KEYS],256,16384,'cuda')
        refined['template_id']=batch.template_id
        refined['family'],refined['bank']=batch.family,batch.bank
        refined['frozen_water']=refined.ice_kg
        rows.append(refined);parts.append(detector(raw));stats.append(s)
    f=pd.concat(rows,ignore_index=True);X=np.vstack(parts)
    y=pd.read_csv(HERE/'refit-native-channels.csv').query("case=='middle'").predicted.to_numpy()
    q=pd.read_csv(HERE/'refit-native-summary.csv').query("case=='middle' and subdivisions==256").fraction_ge2.iloc[0]
    # Minimize TV to the common middle target while satisfying absolute
    # count, D32, the split, tracer and thermodynamic constraints first.
    fit=Fit(f,X,'exact')
    A=np.column_stack((X[:,:20].T/INDEX,np.zeros((20,20))))
    split=np.r_[X[:,23]-q*X[:,BROAD],np.zeros(20)]
    fit.eq=np.vstack((fit.eq,split));fit.b_eq=np.r_[fit.b_eq,0.]
    fit.b[-40:]=np.stack((-y,y),axis=1).ravel()
    best=fit.solve()
    if best is None:raise RuntimeError('No base fit')
    best_tv=np.abs((best@X)[:20]/INDEX-y).sum()/2
    records=[];members=[];channels=[]
    for name,tol in [('equal native channels',0.),('matched histogram',1e-7),('best plus 0.01 percent',None),('1 percent shape',None)]:
        this=Fit(f,X,'exact')
        this.eq=np.vstack((this.eq,split));this.b_eq=np.r_[this.b_eq,0.]
        this.b[-40:]=np.stack((-y,y),axis=1).ravel()
        this.cap=min(0.01,best_tv+.0001) if name=='best plus 0.01 percent' else .01
        if tol==0.:
            # One redundant equality follows from the absolute index. The
            # saved anchor is rounded to the precision of its CSV writer.
            used=np.arange(20)!=BROAD
            this.eq=np.vstack((this.eq,A[used]))
            this.b_eq=np.r_[this.b_eq,(y/y.sum())[used]]
        elif tol:
            this.A=np.vstack((this.A,A,-A));this.b=np.r_[this.b,y+tol,-y+tol]
        for side in ['low','high']:
            w=this.solve(side)
            if w is None:
                records.append(dict(criterion=name,extremum=side,feasible=False));continue
            obs=metric(w,X,f);h=(w@X)[:20]/INDEX
            st=summary(w,f)
            assert abs(obs['optical_D32']-2.8)<1e-7 and abs(obs['fraction_ge2']-q)<1e-7
            assert abs(obs['apparent_index']/2.5e15-1)<1e-7 and abs(obs['harmonic_N2O_ppbv']-5.92118946)<1e-6
            if tol is not None:assert max(abs(h-y))<tol+1e-8
            for vals,measure,lo,hi in gates(f)[0]:
                value=w@(measure*vals)/(w@measure)
                assert lo-1e-7<=value<=hi+1e-7,(lo,value,hi)
            records.append(dict(criterion=name,extremum=side,feasible=True,bank_trajectories=len(f),
                      best_TV_to_middle=best_tv,TV_to_middle=np.abs(h-y).sum()/2,max_bin_error=max(np.abs(h-y)),**obs,**st))
            for j in range(20):
                channels.append(dict(criterion=name,extremum=side,lower_um=EDGES[j],upper_um=EDGES[j+1],
                           target_empirical=TARGET[j],target_middle=y[j],refined=h[j]))
            for i in np.flatnonzero(w>1e-10):
                a=f.iloc[i]
                members.append(dict(criterion=name,extremum=side,bank=a.bank,template_id=a.template_id,
                           source_fraction=w[i],family=a.family,age_s=a.age_s,ice_kg=a.ice_kg,
                           parcel_volume_m3=a.parcel_volume_m3,water_vapor_kg=a.water_vapor_kg,
                           temperature_K=a.temperature_K,tracer_excess_ppbv=a.tracer_excess_ppbv))
    for name,data in [('inputs',params),('profiles',records),('members',members),('channels',channels)]:
        pd.DataFrame(data).to_csv(HERE/('refined-'+name+'.csv'),index=False,float_format='%.12g')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip()
    (HERE/'refined-run.json').write_text(json.dumps(dict(gpu=gpu,batches=stats,common_split=q,
                   best_TV_to_middle=best_tv),indent=2)+'\n')
    print(pd.DataFrame(records).to_string(index=False,columns=['criterion','extremum','feasible','TV_to_middle','max_bin_error','TV','mass_kg_per_kg']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--full-bank',action='store_true')
    main(p.parse_args().full_bank)

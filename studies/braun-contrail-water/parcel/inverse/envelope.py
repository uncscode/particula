# %% Discriminate missing physics from a restrictive mixture parameterization.
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from fit import COLORS, get_bank, make_ops
from response import EDGES,OBS,ROOT

def ordered(meta,families,color):
    m=meta[(meta.spectrum==color)&meta.family.isin(families)].copy()
    m['log_age']=np.round(np.log(m.age_s/(m.distance_m/100)),6)
    keys=['family','temp_offset_K','rh_offset_pct','dilution_scale','log_age','kappa_multiplier']
    if m.duplicated(keys).any():raise ValueError('Duplicate factorial cell')
    m=m.sort_values(keys)
    return m.index.to_numpy(),m[keys].reset_index(drop=True)

def admissible(groups, sampling, use_count=True,use_d=True, limit_tv=.10):
    # Template weights plus t=1/sampling and a shared min max total-variation
    # evaluation by a grid of fixed TV cutoffs. Slack variables are absolute
    # unnormalized bin residuals for each color.
    n=len(groups[0][1]); nb=len(EDGES)-1
    nvar=n+1+len(groups)*nb
    eq=np.zeros((1,nvar));eq[0,:n]=1.
    mat=[];rhs=[]
    def add(a,h=0):mat.append(a);rhs.append(h)
    for g,(c,op) in enumerate(groups):
        h=op[:,:nb];N=h.sum(1)
        obs=OBS[c];dg=obs['ED'];ind=obs['index']/1e15
        if use_count:
            a=np.zeros(nvar);a[:n]=N;a[n]=-1.25*ind;add(a)
            a=np.zeros(nvar);a[:n]=-N;a[n]=.75*ind;add(a)
        # Avoid nonphysical all-zero matches of homogeneous constraints.
        a=np.zeros(nvar);a[:n]=-N;add(a,-1e-7)
        if use_d:
            a=np.zeros(nvar);a[:n]=op[:,-4]-(dg+.30)*op[:,-5];add(a)
            a=np.zeros(nvar);a[:n]=(dg-.30)*op[:,-5]-op[:,-4];add(a)
        for j in range(nb):
            resid=h[:,j]-obs['fraction'][j]*N
            a=np.zeros(nvar);a[:n]=resid;a[n+1+g*nb+j]=-1;add(a)
            a=np.zeros(nvar);a[:n]=-resid;a[n+1+g*nb+j]=-1;add(a)
        a=np.zeros(nvar);a[:n]=-2*limit_tv*N;a[n+1+g*nb:n+1+(g+1)*nb]=1;add(a)
    return linprog(np.zeros(nvar),A_ub=mat,b_ub=rhs,A_eq=eq,b_eq=[1.],
        bounds=[(0,None)]*n+[(.5,2.) if sampling else (1.,1.)]+[(0,None)]*(nvar-n-1),
        method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})

def main(tag,dest):
    meta,raw=get_bank(tag);rows=[];diagnostics=[]
    for scale,sigma in [(1.,.04),(.9,.04),(1.1,.04),(1.,.08)]:
        op=make_ops(raw,scale,sigma)
        families=list(meta.family.unique())
        for subset in [[f] for f in families]+[families]:
            cases={};reference=None
            for c in COLORS:
                idx,key=ordered(meta,subset,c)
                if reference is None:reference=key
                elif not reference.equals(key):
                    raise ValueError('Forward source parameters differ across passage tests')
                cases[c]=op[idx]
                h=op[idx,:-5];n=h.sum(1);positive=n>1e-10
                tail=EDGES[:-1]>=20
                if scale==1. and sigma==.04:
                    diagnostics.append(dict(family='+'.join(subset),spectrum=c,templates=len(idx),detectable=int(positive.sum()),
                        min_detected_index=float(n.min()*1e15),max_detected_index=float(n.max()*1e15),
                        max_detectable_D32_um=float(np.max(op[idx,-4][positive]/op[idx,-5][positive])) if positive.any() else None,
                        max_template_ice_diameter_um=float(np.max(np.where(raw['ice_count_per_kg'][idx]>0,
                                                                                raw['ice_diameter_um'][idx],0.))),
                        observed_fraction_above_20=OBS[c]['fraction'][tail].sum(),
                        max_predicted_fraction_above_20=np.max((h[:,tail].sum(1)[positive]/n[positive]),initial=0)))
            for colors in ([COLORS[0]],[COLORS[1]],[COLORS[2]],COLORS):
                groups=[(c,cases[c]) for c in colors]
                for sampling in [False,True]:
                    for count,diam in [(True,True),(True,False),(False,True),(False,False)]:
                        if (scale,sigma)!=(1.,.04) and not (count and diam):continue
                        def solve(tv):
                            return admissible(groups,sampling,use_count=count,use_d=diam,limit_tv=tv)
                        reference_pass=solve(.1).success
                        lo,hi=0.,1.
                        if solve(hi).success:
                            for _ in range(10):
                                mid=(lo+hi)/2
                                if solve(mid).success:hi=mid
                                else:lo=mid
                            minimal_tv=hi
                        else:minimal_tv=np.nan
                        rows.append(dict(family='+'.join(subset),colors='+'.join(colors),sampling_ratio_fitted=sampling,
                             constrained_index=count,constrained_D32=diam,optical_scale=scale,optical_log_sd=sigma,
                             feasible_at_TV_010=reference_pass,minimal_TV_upper=minimal_tv))
    pd.DataFrame(rows).to_csv(dest/'unrestricted.csv',index=False,float_format='%.10g')
    pd.DataFrame(diagnostics).to_csv(dest/'support.csv',index=False,float_format='%.10g')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bank',default='bank');p.add_argument('--output',type=Path,default=ROOT/'final')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);main(a.bank,a.output)

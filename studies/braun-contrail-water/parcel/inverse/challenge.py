# %% Passage-specific feasibility versus a common history mix at all three encounters.
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

from envelope import admissible
from fit import COLORS,get_bank,make_ops
from response import OBS,ROOT

def prescribed_keys(meta):
    m=meta.copy()
    if 'switch_fraction' not in m:m['switch_fraction']=0.
    if 'core_length_m' not in m:m['core_length_m']=0.
    m['first_RHi']=np.where(m.switch_fraction>0,m.get('early_rhi',0.),0.)
    keys=['family','seed_cm3','median_dry_nm','geometric_sigma','alpha','kappa','rh_offset_pct','temp_offset_K',
          'relative_age','dilution_scale','first_RHi','switch_fraction','core_length_m']
    return keys,m

def make_sets(meta,op):
    keys,m=prescribed_keys(meta)
    allcases={};ids={}
    for c in COLORS:
        one=m[m.spectrum==c].copy().set_index(keys)
        if one.index.duplicated().any():raise ValueError("Duplicated prescribed history")
        ids[c]=one.template_id
        allcases[c]=op[one.template_id.to_numpy(int)]
    common=ids[COLORS[0]].index
    for c in COLORS[1:]:common=common.intersection(ids[c].index,sort=False)
    return allcases,{c:op[ids[c].loc[common].to_numpy(int)] for c in COLORS}

def analyze(label,one,shared,rows,ratios,scale,spread):
    for c in COLORS:
        N=one[c][:,:20].sum(1);pos=N>0
        ED=np.divide(one[c][:,-4],one[c][:,-5],out=np.zeros_like(N),where=one[c][:,-5]>0)
        for cnt,ed in [(1,1),(1,0),(0,1),(0,0)]:
            if (scale,spread)!=(1.,.04) and not(cnt and ed):continue
            def solve(tv):
                return admissible([(c,one[c])],False,bool(cnt),bool(ed),tv)
            part=solve(.1)
            if solve(1.).success:
                lo,hi=0.,1.
                for _ in range(10):
                    mid=(lo+hi)/2
                    if solve(mid).success:hi=mid
                    else:lo=mid
            else:hi=np.nan
            rows.append(dict(bank=label,colors=c,optical_scale=scale,optical_log_sd=spread,
                templates=len(N),require_index=cnt,require_ED=ed,feasible=part.success,
                minimum_TV_upper=hi,maximum_template_ED=ED[pos].max(initial=0.)))
    for c in COLORS[1:]:
        n=shared['orange'][:,:20].sum(1);v=shared[c][:,:20].sum(1);occ=v>0
        ratio=np.inf if np.any(n[~occ]>0) else np.max(n[occ]/v[occ],initial=0)
        ratios.append(dict(bank=label,comparison='orange/'+c,optical_scale=scale,optical_log_sd=spread,
                matched_templates=len(n),unmatched_orange=len(one['orange'])-len(n),
                observed_ratio=OBS['orange']['index']/OBS[c]['index'],maximum_ratio=ratio,
                minimum_relative_sampling_shift=(OBS['orange']['index']/OBS[c]['index'])/ratio))
    # Failure of this favorable feasibility test bounds all actual common-history fits.
    joint=admissible([(c,shared[c]) for c in COLORS],True,True,True,.10)
    rows.append(dict(bank=label,colors='+'.join(COLORS),optical_scale=scale,optical_log_sd=spread,
            templates=len(shared['orange']),require_index=1,require_ED=1,
            feasible=joint.success,minimum_TV_upper=np.nan,maximum_template_ED=np.nan))

def main():
    result=[];ratios=[]
    for scale,sigma in [(1.,.04),(1.,0),(.9,.04),(1.1,.04)]:
        combined={c:[] for c in COLORS};matched={c:[] for c in COLORS}
        for tag in ['fine','humidity','history']:
            meta,raw=get_bank(tag)
            op=make_ops(raw,scale,sigma);one,shared=make_sets(meta,op)
            analyze(tag,one,shared,result,ratios,scale,sigma)
            for c in COLORS:
                combined[c].append(one[c]);matched[c].append(shared[c])
        analyze('union',{c:np.vstack(z) for c,z in combined.items()},
                {c:np.vstack(z) for c,z in matched.items()},result,ratios,scale,sigma)
        pd.DataFrame(result).to_csv(ROOT/'challenge.csv',index=False,float_format='%.11g')
        pd.DataFrame(ratios).to_csv(ROOT/'challenge-ratios.csv',index=False,float_format='%.11g')
if __name__=='__main__':
    main()

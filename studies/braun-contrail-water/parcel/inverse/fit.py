# %% Fit low-dimensional source histories on orange and transfer unchanged.
from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from differentiate import Objective
from response import BINS, EDGES, OBS, ROOT, metrics, observation

PHYSICS=ROOT.parent/'physics'
COLORS=['orange','blue','green']
COORDS=['temperature tilt','humidity tilt','dilution tilt','residence tilt']

def get_col(meta,*names):
    for name in names:
        if name in meta:
            return meta[name].to_numpy(dtype=float)
    raise KeyError(f'Missing one of {names} in {list(meta)}')

def features(meta):
    raw=np.column_stack([
        get_col(meta,'temp_offset_K','temperature_offset_K','temperature_offset_k','delta_T','temp_offset','T_offset_K'),
        get_col(meta,'rh_offset_pct'),
        np.log(get_col(meta,'dilution_scale')),
        np.log(get_col(meta,'age_s')/(get_col(meta,'distance_m')/100.)),
    ])
    center=(raw.max(0)+raw.min(0))/2
    half=(raw.max(0)-raw.min(0))/2
    x=np.zeros_like(raw)
    np.divide(raw-center,half,out=x,where=half>1e-8)
    return x,raw

def get_bank(tag):
    meta=pd.read_csv(PHYSICS/(tag+'.csv'))
    raw=np.load(PHYSICS/(tag+'.npz'))
    if len(raw['ice_diameter_um'])!=len(meta):
        raise ValueError('The indexed bank and its metadata have different lengths')
    if 'release_N2O_kg' in raw and np.ptp(raw['release_N2O_kg'])>1e-10:
        raise ValueError('Unequal source-tracer releases require renormalization.')
    return meta,raw

def make_ops(raw,scale,sigma):
    extra={}
    if 'ice_water_mass_per_particle_kg' in raw:
        extra={'mass_per_particle':raw['ice_water_mass_per_particle_kg']}
    if 'dry_diameter_um' in raw:
        extra={'dry_diameter':raw['dry_diameter_um']}
    project=observation(raw['ice_diameter_um'],raw['ice_count_per_kg'],scale,sigma,**extra)
    if 'ice_kg' in raw:
        np.testing.assert_allclose(project[:,-1]*917*np.pi/6*1e-3,raw['ice_kg'],rtol=1e-8,atol=1e-9)
    return project

def target(perturb):
    obs=OBS['orange']
    if not perturb:return obs['fraction']
    center=np.sqrt(EDGES[1:]*EDGES[:-1]); direction=np.sign(center-obs['ED'])
    p=obs['fraction']*10**(direction*perturb/41.2)
    return p/p.sum()

def fitting(x,op,observed,param_sample,starts):
    obj=Objective(x,op,observed,OBS['orange']['index'])
    bounds=[(-2,2) if np.ptp(col)>1e-8 else (0.,0.) for col in x.T]
    bounds+=[(-np.log(2),np.log(2)) if param_sample else (0.,0.)]
    best=None;trials=[]
    for start in starts:
        res=minimize(obj,start,jac=True,bounds=bounds,method='L-BFGS-B',
            options={'ftol':1e-12,'gtol':1e-7,'maxiter':150,'maxls':30})
        if not np.isfinite(res.fun):raise ValueError(res.message)
        trials.append([float(res.fun),int(res.nfev),bool(res.success)])
        if best is None or res.fun<best.fun:best=res
    return best.x,float(best.fun),trials

def gradient_check(x,op):
    model=Objective(x,op,OBS['orange']['fraction'],OBS['orange']['index'])
    theta=np.asarray([.39,-.52,.29,-.61,.07])
    start=time.perf_counter()
    loss,gradient=model(theta)
    h=2e-5
    fd=np.array([(model(theta+e*h)[0]-model(theta-e*h)[0])/(2*h) for e in np.eye(len(theta))])
    if not np.allclose(gradient,fd,rtol=5e-5,atol=2e-5):raise ValueError([gradient,fd])
    return dict(score=loss,gradient=gradient.tolist(),finite_difference=fd.tolist(),
                max_abs=float(np.max(np.abs(gradient-fd))))

def grid_per_case(meta,family,color,restrict):
    mask=(meta.family==family)&(meta.spectrum==color)
    # Restrict to whole combinations only, preserving equal representation
    # at every retained factorial level.
    if restrict:
        for col,keep in restrict.items():mask&=np.isclose(meta[col],keep)
    sl=np.flatnonzero(mask)
    if not len(sl):raise ValueError((family,color,restrict))
    x,z=features(meta.iloc[sl])
    return sl,x,z

def prediction(theta,grid,operators):
    sl,x,z=grid
    logw=x@theta[:4];w=np.exp(logw-logw.max());w/=w.sum()
    return w,w@operators[sl]

def run(tag,dest):
    dest.mkdir(exist_ok=True,parents=True); meta,raw=get_bank(tag)
    rows=[];hist=[];parameters=[];gradlogs=[];triallogs=[];weightrows=[]
    # Four alternates are one-at-a-time; the two signed plateau perturbations
    # are changes to orange calibration only. Holdout scores retain fixed data.
    experiments=[('central',1.,.04,0),('sharp',1.,0.,0),('wide',1.,.08,0),
                 ('small optical',.9,.04,0),('large optical',1.1,.04,0),
                 ('lower large plateaus',1.,.04,-2),('higher large plateaus',1.,.04,2)]
    op_cache={}
    starts=[np.zeros(5),np.array([-1.2,.9,-.9,1.2,0]),np.array([1.1,-1.1,1.4,-1.3,0])]
    for label,scale,sigma,perturb in experiments:
        if (scale,sigma) not in op_cache:op_cache[(scale,sigma)]=make_ops(raw,scale,sigma)
        op=op_cache[(scale,sigma)]
        for family in meta.family.unique():
            grids={c:grid_per_case(meta,family,c,None) for c in COLORS}
            sl,x,z=grids['orange']
            if label=='central':
                gradlogs.append(dict(family=family,**gradient_check(x,op[sl])))
            for response in ['co-sampled','sampling ratio fit']:
                theta,loss,trials=fitting(x,op[sl],target(perturb),response=='sampling ratio fit',starts)
                ident=dict(family=family,calibration=label,response=response)
                parameters.append(dict(**ident,loss=loss,optical_scale=scale,optical_log_sd=sigma,
                      sampling_ratio=np.exp(theta[-1]),**dict(zip(COORDS,theta[:4]))))
                for n,(score,calls,ok) in enumerate(trials):
                    triallogs.append(dict(**ident,start=n,score=score,calls=calls,converged=ok))
                for color,grid in grids.items():
                    sl2,x2,z2=grid
                    w,vec=prediction(theta,grid,op)
                    results=metrics(vec,OBS[color],np.exp(theta[-1]))
                    if not abs(sum(w)-1)<1e-10:raise ValueError('Unnormalized mix')
                    results['match']=bool(abs(results['count_error_fraction'])<=.25 and
                        results['total_variation']<=.10 and abs(results['D32_error_um'])<=.30)
                    obs=OBS[color]['fraction'];total=vec[:-5].sum()
                    for i,(num,q) in enumerate(zip(vec[:-5],obs)):
                        f=num/total if total>0 else 0.
                        hist.append(dict(**ident,spectrum=color,lower_um=EDGES[i],upper_um=EDGES[i+1],
                            observed_fraction=q,predicted_fraction=f,predicted_index_bin=num*1e15*np.exp(theta[-1]),
                            observed_index_bin=q*OBS[color]['index']))
                    for field in ['ice_kg','water_vapor_kg','liquid_kg','tracer_excess_ppbv','age_s']:
                        if field in raw:results['template_mean_'+field]=float(w@raw[field][sl2])
                    if label=='central':
                        for j,ww in zip(sl2,w):
                            weightrows.append(dict(**ident,spectrum=color,template_row=j,source_fraction=ww))
                    results['effective_template_count']=1/sum(w*w)
                    for cname,value in zip(['mean_temp_offset_K','mean_rh_offset_pct',
                              'mean_log_dilution_scale','mean_log_relative_age'],w@z2):results[cname]=value
                    rows.append(dict(**ident,spectrum=color,**results))
    for file,records in [('fits',rows),('histograms',hist),('parameters',parameters),
                          ('optimizer-starts',triallogs),('central-mixes',weightrows)]:
        pd.DataFrame(records).to_csv(dest/(file+'.csv'),index=False,float_format='%.10g')
    (dest/'gradient.json').write_text(json.dumps(gradlogs,indent=2)+'\n')
    return pd.DataFrame(rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bank',default='bank')
    parser.add_argument('--output',type=Path,default=ROOT/'final')
    a=parser.parse_args()
    f=run(a.bank,a.output)
    print(f[(f.calibration=='central')&(f.response=='co-sampled')][['family','spectrum',
        'predicted_index','total_variation','D32_um','match']].to_string(index=False))

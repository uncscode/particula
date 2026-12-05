# %% Load the measured spectra and specify the interval observation operator.
from pathlib import Path
import argparse
import csv
import json

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.optimize import isotonic_regression

PACKET = Path(__file__).resolve().parent
STATES = ['bare', 'pristine', 'dried', 'compact']


def load():
    """Read Figure 11a with the original INKA column ordering."""
    with (PACKET / "spectra.csv").open(newline="") as source:
        columns = ("S_ice", "S_ice_max", "S_ice_min", "f_ice", "df_ice")
        grouped = {state: [] for state in STATES}
        for row in csv.DictReader(source):
            grouped[row["coating"]].append([float(row[key]) for key in columns])
    return {state: np.asarray(records) for state, records in grouped.items()}


def smooth(rows, x):
    return np.interp(x, rows[:, 0], isotonic_regression(rows[:, 3]).x)


def save_csv(path, rows):
    with path.open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# %% Fit the space of continuous monotone activation spectra.
# For a data rectangle [L,U] x [a,b], a spectrum F intersects it exactly
# when F(L)<=b and F(U)>=a. Piecewise linear interpolation is sufficient.
def fit(data, mode, *, cutoff=0, weak=False, span=1., organic=0.,
        objective='min_q', peak=1.31774, save=None, pristine_rule='upper', tail_start=None,
        slope_limit=None, delay=0., fixed_q=None):
    rows = {k:v.copy() for k,v in data.items() if k != 'compact'}
    d = rows['dried']
    rows['dried'] = d[(d[:,3] >= cutoff) & ((d[:,0] <= 1.20) if weak else True)]
    for state,v in rows.items():
        if state=='bare':
            v[:,:3]+=delay
        v[:,1:3] = v[:, :1] + span*(v[:,1:3]-v[:, :1])
    knots = np.unique(np.concatenate([[peak] if tail_start is None else [peak,tail_start], *[v[:,1:3].ravel() for v in rows.values()]]))
    n = len(knots)
    blocks = 2 if mode == 'random' else 3
    q = n*blocks
    rr,cc,vv,rhs = [],[],[],[]
    def le(terms,b):
        row=len(rhs)
        for i,a in terms:
            rr.append(row); cc.append(i); vv.append(a)
        rhs.append(b)
    # Random: blocks qB, (1-q)P. Selected: A, (1-q)P, U.
    # For selected exposure A+U=B, with both subpopulations monotone.
    for block in range(blocks):
        offset=block*n
        for j in range(n-1):
            le([(offset+j,1),(offset+j+1,-1)],0)
        if block==0:
            le([(offset+n-1,1),(q,-1)],0)
        else:
            le([(offset+n-1,1),(q,1)],1)
    if tail_start is not None:
        assert mode=='random'
        for j in range(n-1):
            if knots[j]<tail_start:
                continue
            dx=knots[j+1]-knots[j]
            if slope_limit is not None:
                le([(j+1,1),(j,-1),(q,-slope_limit*dx)],0)
            elif j+2<n:
                dy=knots[j+2]-knots[j+1]
                # Later secant slope may not exceed the preceding one.
                le([(j+2,dx),(j+1,-(dx+dy)),(j,dy)],0)
    for state, v in rows.items():
        for nominal,high,low,value,error in v:
            if state=='pristine' and pristine_rule=='floor':
                error+=.000005
            for x,sign,y in [(low,1,min(1,value+error)),
                             (high,-1,max(0,value-error-(organic if state=='dried' else 0)))]:
                if state=='pristine' and pristine_rule=='upper' and sign==-1:
                    continue
                j=np.searchsorted(knots,x)
                if state=='dried':
                    le([(j,sign),(n+j,sign)],sign*y)
                elif state=='pristine':
                    le([(n+j,sign),(q,sign*y)],sign*y)
                elif mode=='random':
                    le([(j,sign),(q,-sign*y)],0)
                else:
                    le([(j,sign),(2*n+j,sign)],sign*y)
    mat=coo_matrix((vv,(rr,cc)),shape=(len(rhs),q+1)).tocsr()
    variable_bounds=[(0,1)]*q+([(fixed_q,fixed_q)] if fixed_q is not None else [(0,1)])
    obj=np.zeros(q+1)
    if objective=='max_peak':
        j=np.searchsorted(knots,peak)
        obj[j]=obj[n+j]=-1
    else:
        obj[q]=1 if objective=='min_q' else -1
    sol=linprog(obj,A_ub=mat,b_ub=rhs,bounds=variable_bounds,method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if sol.status==2:
        return None
    assert sol.success, sol.message
    assert np.max(mat@sol.x-rhs)<2e-8
    if save:
        z=sol.x; frac=z[q]
        b=z[:n]/frac if mode=='random' else z[:n]+z[2*n:3*n]
        np.savetxt(save,np.column_stack([knots,b,z[n:2*n]/(1-frac),z[:n]+z[n:2*n],z[:n]]),
                   delimiter=',',header='Sice,bare,pristine,dried,exposed_and_active_per_core',comments='')
    return float(-sol.fun if objective=='max_peak' else sol.x[q])


def calculate(out):
    data=load()
    summary=[]; bounds=[]
    for k,v in data.items():
        good=np.flatnonzero(v[:,3]>=.001)
        summary.append(dict(state=k,rows=len(v),first_observed_0p1pct=float(v[good[0],0]) if len(good) else None,
                            last_s=float(v[-1,0]),last_fraction=float(v[-1,3])))
    save_csv(out/'reference.csv',summary)
    for mode in ['random','selective']:
        for cut in [0,.001]:
            for subset in ['weak','all']:
                kw=dict(cutoff=cut,weak=subset=='weak')
                lo=fit(data,mode,**kw)
                hi=fit(data,mode,objective='max_q',**kw)
                maxpeak=fit(data,mode,objective='max_peak',**kw)
                bounds.append(dict(model=mode,cutoff=cut,subset=subset,min_q=lo,max_q=hi,max_peak_active=maxpeak))
                if lo is not None and subset=='all':
                    fit(data,mode,save=out/f'witness-{mode}-{cut:g}.csv',**kw)
    save_csv(out/'fits.csv',bounds)
    quality=[]
    for treatment in ['raw','floor','upper']:
        for mode in ['random','selective']:
            for cut in [0,.001]:
                kw=dict(cutoff=cut,pristine_rule=treatment)
                quality.append(dict(pristine=treatment,model=mode,cutoff=cut,
                    min_q=fit(data,mode,**kw),max_q=fit(data,mode,objective='max_q',**kw)))
    save_csv(out/'pristine-sensitivity.csv',quality)
    # Is overlap possible using only a fraction of each instrument's horizontal range?
    sens=[]
    for span in [.1,.25,.5,.75,.875,.9375,1.]:
        for cut in [0,.001]:
            for mode in ['random','selective']:
                sens.append(dict(range_multiplier=span,cutoff=cut,model=mode,
                                 min_q=fit(data,mode,span=span,cutoff=cut),
                                 max_q=fit(data,mode,span=span,cutoff=cut,objective='max_q')))
    save_csv(out/'humidity.csv',sens)
    rows=data['dried']; s=rows[-1,0]; h=rows[-1,1]; lo=rows[-1,3]-rows[-1,4]
    compact=data['compact']; ordered=compact[compact[:,2]>=h]
    cap=float(np.min(ordered[:,3]+ordered[:,4]))
    # The digest's specified pairs can be replayed even where stricter rows exist.
    def row(key,x):return data[key][np.flatnonzero(data[key][:,0]==x)[0]]
    b=row('bare',1.09615); w=row('dried',1.15875); p=row('pristine',1.44081)
    upper=(w[3]+w[4])/(b[3]-b[4]); pmax=p[3]+p[4]
    lower=(lo-pmax)/(1-pmax)
    obs=dict(weak_pair_max_q=upper,strong_pair_min_q=lower,
             extra_beyond_weak_per_100=100*(lo-(upper+(1-upper)*pmax)),
             strong_min=lo,compact_max=cap,retention_max=cap/lo,
             selective_loss_min=(lo-cap)/(1-cap),contaminant_max=.001*62/38,
             organic_random_min_q=fit(data,'random',organic=.001*62/38))
    # Weak calibration uses only points inside BOTH reference domains. No unmeasured
    # bare continuation enters this point estimate. Weight all measured fractions equally.
    b,p=data['bare'],data['pristine']
    matched=rows[(rows[:,0]<=1.2)&(rows[:,0]<=b[-1,0])&(rows[:,0]>=p[0,0])]
    y=matched[:,3]; B=smooth(b,matched[:,0]); P=smooth(p,matched[:,0])
    q=float(np.clip(np.dot(B-P,y-P)/np.dot(B-P,B-P),0,1))
    obs.update(central_fit_q=q,n_fit=len(y),fit_min_s=matched[0,0],fit_max_s=matched[-1,0])
    with (out/'bounds.json').open('w') as f:json.dump(obs,f,indent=2)
    forecast=[]
    for x in [1.17,1.19,1.22,1.26,s]:
        pristine=smooth(p,x)
        blo=smooth(b,x); bhi=blo if x<=b[-1,0] else 1.
        forecast.append(dict(Sice=x,random_low=q*blo+(1-q)*pristine,
                             random_high=q*bhi+(1-q)*pristine,
                             dried=smooth(rows,x),compact=smooth(compact,x),pristine=pristine))
    save_csv(out/'forecast.csv',forecast)
    grid=np.unique(np.r_[np.linspace(1.17,s,360),b[-1,0],np.nextafter(b[-1,0],2.)])
    P=smooth(p,grid); B=smooth(b,grid)
    np.savetxt(out/'forecast-band.csv',np.c_[grid,q*B+(1-q)*P,q*np.where(grid<=b[-1,0],B,1)+(1-q)*P],
               delimiter=',',header='Sice,random_low,random_high',comments='')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path); args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);calculate(args.output)

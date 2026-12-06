# %% Bound moments at each time, permitting arbitrary particle sizes in each bin.
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, block_diag

from extract import density, diameter

ROOT=Path(__file__).resolve().parent
WATER=8.938
COEFF=917*np.pi/6*1e-18

def build_problem(frame, all_bins, scenario, resolution):
    y=np.asarray(frame.y_plateau)
    left=np.asarray(frame.x_left)
    right=np.asarray(frame.x_right)
    missing=~np.isfinite(y)
    uncertain=scenario in ('reading','overlap')
    dx=2.0 if uncertain else 0.
    dy=2.0 if uncertain else 0.
    lo=np.clip(diameter(left-dx),0.5,50)
    hi=np.clip(diameter(right+dx),0.5,50)
    # Independent bin-width envelopes relax shared-edge constraints; a
    # resulting extreme need not correspond to one consistent edge shift.
    minwidth=np.maximum(0,np.log10(np.clip(diameter(right-dx),.5,50)/
                                     np.clip(diameter(left+dx),.5,50)))
    maxwidth=np.log10(hi/lo)
    low=np.nan_to_num(density(y+dy))*minwidth
    high=np.nan_to_num(density(y-dy))*maxwidth
    if uncertain:
        # Trace wholly below the panel (bottom is y=241), unmarked plateau.
        high[missing]=density(241-dy)*maxwidth[missing]
        if scenario=='overlap':
            # The legend covers y >= 176 and x <= 251. Permit a completely
            # hidden plateau under its entire painted area in each absent bin.
            legend=missing & (left<251) & (right>57)
            high[legend]=np.maximum(high[legend],density(176-dy)*maxwidth[legend])
            # If an absent trace were covered by a later plotted colored
            # trace exactly, it could have that visible trace's full height.
            color=frame.color.iloc[0]
            covered_by={'blue':['orange','green'],'orange':['green'],'green':[]}
            for later in covered_by[color]:
                y_later=np.asarray(all_bins.loc[all_bins.color==later,'y_plateau'])
                candidate=np.nan_to_num(density(y_later-dy))*maxwidth
                high[missing]=np.maximum(high[missing],candidate[missing])
    # Normalize constraints by a nominal count so variables remain order one.
    norm=np.sum(np.nan_to_num(density(y))*np.log10(frame.upper_um/frame.lower_um))
    low/=norm; high/=norm
    use=np.flatnonzero(high>0)
    low,high=low[use],high[use]
    d=np.concatenate([np.geomspace(lo[j],hi[j],resolution+1) for j in use])
    sizes=resolution+1
    s=np.repeat(high,sizes)
    mat=block_diag([np.ones((1,sizes)) for _ in use],format='csr')
    # w is the number at each support point divided by its bin scale s.
    # Auxiliary t = reciprocal total counts (in normalized units).
    limits=vstack([hstack((mat,csr_matrix(-np.ones((len(use),1))))),
                   hstack((-mat,csr_matrix((low/high)[:,None])))],format='csr')
    rhs=np.zeros(2*len(use))
    eq=csr_matrix(np.r_[s,0][None,:])
    return use,d,s,limits,rhs,eq

def solve(frame, all_bins, scenario, resolution, ed_tolerance, sign):
    use,d,s,limits,rhs,eq=build_problem(frame,all_bins,scenario,resolution)
    target=frame.effective_diameter_um.iloc[0]
    aei=frame.aei_per_kg.iloc[0]
    bounds=limits
    if ed_tolerance is not None:
        # Common positive second moment allows two linear inequalities.
        upper=s*d**2*(d-(target+ed_tolerance))
        lower=s*d**2*((target-ed_tolerance)-d)
        bounds=vstack((limits,csr_matrix(np.r_[upper,0]),csr_matrix(np.r_[lower,0])))
        rhs=np.r_[rhs,0.,0.]
    objective=np.r_[s*d**3*COEFF*aei,0.]
    sol=linprog(sign*objective,A_ub=bounds,b_ub=rhs,A_eq=eq,b_eq=[1.],
                bounds=(0,None),method='highs',
                options={'primal_feasibility_tolerance':1e-9,
                         'dual_feasibility_tolerance':1e-9,
                         'ipm_optimality_tolerance':1e-10})
    if not sol.success:
        raise ValueError(sol.message)
    p=sol.x[:-1]*s
    assert abs(p.sum()-1)<1e-7 and min(p)>-1e-7
    m3=p@d**3
    ed=m3/(p@d**2)
    if ed_tolerance is not None:
        assert abs(target-ed)<ed_tolerance+1e-5
    return m3*COEFF*aei, ed, (d,p,np.repeat(use,resolution+1))

def main():
    all_bins=pd.read_csv(ROOT/"bins.csv")
    results=[]; replay=[]
    for color,frame in all_bins.groupby("color",sort=False):
        for scenario in ['ink','reading','overlap']:
            for n in [8,32,128]:
                for tol in [None,0.05,0.0]:
                    for sign in [1,-1]:
                        mass,ed,solution=solve(frame,all_bins,scenario,n,tol,sign)
                        row=dict(color=color,scenario=scenario,intervals_per_bin=n,
                                 effective_tolerance_um='free' if tol is None else tol,
                                 bound='lower' if sign==1 else 'upper',mass_kg_kg=mass,
                                 effective_um=ed)
                        results.append(row)
                        if scenario=='ink' and n==128 and tol==0.:
                            d,p,j=solution
                            replay.extend(dict(**row,bin_index=k,diameter_um=dd,
                                               number_fraction=pp) for dd,pp,k
                                          in zip(d,p,j) if pp>1e-14)
    pd.DataFrame(results).to_csv(ROOT/'bounds.csv',index=False,float_format='%.11g')
    pd.DataFrame(replay).to_csv(ROOT/'witness.csv',index=False,float_format='%.13g')

if __name__ == '__main__':
    main()

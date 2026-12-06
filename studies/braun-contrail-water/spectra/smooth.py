# %% Quantify concentration needed to meet diameter and water constraints.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, linprog
from scipy.sparse import block_diag, csr_matrix, eye, hstack, vstack

from shared import COEFF, WATER

ROOT=Path(__file__).resolve().parent

def cap(frame,n,tol,relax=False,mass_multiplier=1.):
    use=frame.number_fraction>0
    f=frame[use]; p=f.number_fraction.to_numpy(); aei=f.aei_per_kg.iloc[0]
    # Exact cell moments for constant number density per unit log diameter.
    edges=np.stack([np.geomspace(a,b,n+1) for a,b in zip(f.lower_um,f.upper_um)])
    a=edges[:,:-1]; b=edges[:,1:]; width=np.log(b/a)
    m2=(p[:,None]*(b**2-a**2)/(2*width)/n).ravel()
    m3=(p[:,None]*(b**3-a**3)/(3*width)/n).ravel()
    cells=len(m2)
    # Let t=1/K and each variable v be its density multiplier divided by K.
    # Then 0 <= v <= 1 and each bin has mean(v) = t. Three moment
    # constraints scale homogeneously. Maximizing t minimizes required K.
    g_upper=m3-(2.8+tol)*m2
    g_lower=(2.8-tol)*m2-m3
    budget=m3*COEFF*aei*mass_multiplier
    if relax:
        # A continuous profile with at most K times log-uniform density
        # induces bin-cell counts <= K/n. Let every cell choose its most
        # favorable size independently for each constraint: a lower bound.
        high=2.8+tol; low=2.8-tol
        f_upper=lambda d:d**2*(d-high)
        f_lower=lambda d:d**2*(low-d)
        candidate=np.clip(2*high/3,a,b)
        g_upper=(p[:,None]*np.minimum.reduce([f_upper(a),f_upper(b),f_upper(candidate)])/n).ravel()
        g_lower=(p[:,None]*np.minimum(f_lower(a),f_lower(b))/n).ravel()
        budget=(p[:,None]*a**3/n).ravel()*COEFF*aei*mass_multiplier
    constraints=csr_matrix(np.stack((np.r_[g_upper,0],np.r_[g_lower,0],np.r_[budget,-WATER])))
    eq=hstack((block_diag([np.ones((1,n))/n for _ in p]),csr_matrix(-np.ones((len(p),1)))))
    result=linprog(np.r_[np.zeros(cells),-1],A_ub=constraints,b_ub=[0,0,0],
                A_eq=eq,b_eq=np.zeros(len(p)),bounds=(0,1),method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not result.success or result.x[-1]<=0:
        raise ValueError(result.message)
    u=result.x[:-1]/result.x[-1]
    return 1/result.x[-1],(u@m3)/(u@m2),(u@m3)*COEFF*aei*mass_multiplier

def phi(z):
    """Integral of exp(z t) for t between zero and one."""
    z=np.asarray(z)
    out=np.ones_like(z)
    np.divide(np.expm1(z),z,out=out,where=np.abs(z)>1e-12)
    return out

def power(frame,beta):
    a=frame.lower_um.to_numpy()
    h=np.log(frame.upper_um/a)
    p=frame.number_fraction.to_numpy()
    aei=frame.aei_per_kg.iloc[0]
    def moment(k):
        return p @ (a**k*phi((beta+k)*h)/phi(beta*h))
    m3=moment(3)
    return m3/moment(2),m3*COEFF*aei

def rounded_test(frame):
    # Smooth power-law shape in the broad 1.10–2.82 um channel and a common
    # secondary exponent in all other channels. Bracket roots, since a two-
    # exponent family can give D32 a shallow interior extremum.
    from scipy.optimize import root
    j=np.argmax(frame.number_fraction)
    def vals(z):
        beta=np.full(len(frame),z[1]);beta[j]=z[0]
        return np.array(power(frame,beta))
    for a in (-100.,-50.,-25.,-10.,0.,10.):
        for b in (-30.,-12.,-6.,0.,6.,15.):
            sol=root(lambda z:(vals(z)-[2.8,WATER])/[1.,WATER],[a,b],tol=1e-10)
            if sol.success and np.all(np.isfinite(sol.x)) and np.linalg.norm(vals(sol.x)-[2.8,WATER])<1e-6:
                return sol.x
    return None

def main():
    all_bins=pd.read_csv(ROOT/'bins.csv')
    frame=all_bins[all_bins.color=='orange'].reset_index(drop=True)
    rows=[]
    for n in (32,64,128,256,512,1024,2048):
        for tol in (0.,.05):
            k,ed,mass=cap(frame,n,tol)
            lower,_,_=cap(frame,n,tol,relax=True)
            rows.append(dict(cells_per_bin=n,tolerance_um=tol,continuous_lower=lower,peak_density_multiplier=k,
                             D32_um=ed,mass_kg_kg=mass))
    pd.DataFrame(rows).to_csv(ROOT/'density-cap.csv',index=False,float_format='%.12g')
    rows=[]
    def add(tag,beta,wide=None):
        exponents=np.full(len(frame),float(beta))
        if wide is not None:
            exponents[np.argmax(frame.number_fraction)]=wide
        ed,mass=power(frame,exponents)
        h=np.log(frame.upper_um/frame.lower_um)
        # Largest density relative to a log-uniform distribution in any
        # populated channel. Unpopulated channel shapes are irrelevant.
        mult=np.maximum(1.,np.exp(exponents*h))/phi(exponents*h)
        rows.append(dict(case=tag,beta_other=beta,beta_wide=beta if wide is None else wide,
             D32_um=ed,mass_kg_kg=mass,peak_density_multiplier=max(mult[frame.number_fraction>0])))
    for beta in (-50,-25,-10,-5,0,5):
        add('fixed',beta)
    # D32 need not be monotonic across all powers. Locate every crossing in
    # the tested range and check for any additional zero on a doubled range.
    for target,fun in [('match_D32',lambda b:power(frame,b)[0]-2.8),
                       ('match_water',lambda b:power(frame,b)[1]-WATER)]:
        grid=np.linspace(-180.,80.,521)
        for l,r in zip(grid[:-1],grid[1:]):
            if fun(l)*fun(r)<0: add(target,brentq(fun,l,r))
    coefs=rounded_test(frame)
    if coefs is not None:
        add('match_both',coefs[1],wide=coefs[0])
    pd.DataFrame(rows).to_csv(ROOT/'power-law.csv',index=False,float_format='%.12g')
if __name__=='__main__':
    main()

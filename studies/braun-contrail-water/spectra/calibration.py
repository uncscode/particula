# %% Separate optical moment consistency from the mass calibration.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from smooth import cap
from shared import COEFF, WATER
from extract import density

ROOT=Path(__file__).resolve().parent

def plateaus(frame,tol,budget):
    frame=frame[frame.number_fraction>0]
    a=frame.lower_um.to_numpy();b=frame.upper_um.to_numpy();p=frame.number_fraction.to_numpy()
    aei=frame.aei_per_kg.iloc[0]
    m2=p*(b**2-a**2)/(2*np.log(b/a))
    m3=p*(b**3-a**3)/(3*np.log(b/a))
    # Overall density cancels. Set the smallest permitted raw plateau
    # multiplier to 1, then find the smallest common upper multiplier R.
    n=len(frame); constraint=np.column_stack([np.eye(n),-np.ones(n)])
    constraint=np.vstack([constraint,np.r_[m3-(2.8+tol)*m2,0],np.r_[(2.8-tol)*m2-m3,0]])
    if budget:
        constraint=np.vstack([constraint,np.r_[m3*COEFF*aei-WATER*p,0]])
    sol=linprog(np.r_[np.zeros(n),1.],A_ub=constraint,b_ub=np.zeros(len(constraint)),
                bounds=(1,None),method='highs')
    if not sol.success:raise RuntimeError(sol.message)
    r=sol.x[:-1]; R=sol.x[-1]
    pixels=.5*np.log(R)/np.log(density(0)/density(1))
    return pixels,R**.5,(m3@r)/(m2@r),(m3@r)/(p@r)*COEFF*aei

def main():
    df=pd.read_csv(ROOT/'bins.csv')
    frame=df[df.color=='orange']
    vals=[]
    for tol in [0.,.05]:
        for budget in [False,True]:
            px,fact,ed,mass=plateaus(frame,tol,budget)
            vals.append(dict(D32_tolerance_um=tol,closure=budget,plateau_allowance_px=px,
                             density_multiplier=fact,D32_um=ed,mass_kg_kg=mass))
    pd.DataFrame(vals).to_csv(ROOT/'flat-plateaus.csv',index=False,float_format='%.11g')
    rows=[]
    for ae in (1.,.9,.75,.5):
        for diameter_scale in ([1.,.95,.9,.8] if ae==1 else [1.]):
            mass_multiplier=ae*diameter_scale**3
            lo,_,_=cap(frame,256,.05,relax=True,mass_multiplier=mass_multiplier)
            hi,ed,mass=cap(frame,256,.05,mass_multiplier=mass_multiplier)
            rows.append(dict(index_multiplier=ae,physical_optical_diameter_ratio=diameter_scale,
                        continuous_lower=lo,peak_density_multiplier=hi,D32_um=ed,mass_kg_kg=mass))
    pd.DataFrame(rows).to_csv(ROOT/'mass-calibration.csv',index=False,float_format='%.11g')
if __name__=='__main__':
    main()

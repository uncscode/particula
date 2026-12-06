# %% An additional channel split would directly test the exhaust-only budget.
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack

from moments import build_problem
from shared import WATER, COEFF

ROOT=Path(__file__).resolve().parent

def main():
    all_bins=pd.read_csv(ROOT/'bins.csv')
    f=all_bins[all_bins.color=='orange'].reset_index(drop=True)
    biggest=np.argmax(f.number_fraction);rows=[]
    for scenario in ['ink','overlap']:
        for n in (32,128,512):
            for cut in (1.5,1.8,2.0,2.3):
                use,d,s,limits,rhs,_=build_problem(f,all_bins,scenario,n)
                j=np.repeat(use,n+1)
                # Put an exact support point at the cut. Include both
                # channel endpoints; a threshold receives the benefit of
                # equality when maximizing the fraction crossing it.
                pick=(j==biggest)
                idx=np.flatnonzero(pick)[np.argmin(abs(d[pick]-cut))]
                assert idx not in (np.flatnonzero(pick)[0],np.flatnonzero(pick)[-1])
                d[idx]=cut
                for ae in [1.,.9]:
                    for outer in (False,True):
                        # In the relaxed problem a support point represents
                        # its interval to the next point. Permit each moment
                        # constraint to use the most favorable diameter in
                        # that interval independently, giving a continuous
                        # upper bound; the point grid provides a lower one.
                        high=d.copy()
                        if outer:
                            nxt=np.r_[d[1:],d[-1]]
                            high[:-1]=np.where(j[1:]==j[:-1],nxt[:-1],d[:-1])
                        critical=np.clip(2*2.85/3,d,high)
                        upper=critical**2*(critical-2.85)
                        lower=np.minimum(d**2*(2.75-d),high**2*(2.75-high))
                        constraints=vstack((limits,csr_matrix(np.r_[s*upper,0]),
                                    csr_matrix(np.r_[s*lower,0]),
                                    csr_matrix(np.r_[s*(ae*f.aei_per_kg.iloc[0]*COEFF*d**3-WATER),0])))
                        result=linprog(-np.r_[s*pick*(high>=cut),0],A_ub=constraints,
                                b_ub=np.r_[rhs,0,0,0],A_eq=csr_matrix(np.r_[s*pick,0]),
                                b_eq=[1],bounds=(0,None),method='highs')
                        assert result.success
                        rows.append(dict(ink=scenario,intervals_per_bin=n,AEI_multiplier=ae,
                               cut_um=cut,bound="upper" if outer else "lower",
                               largest_allowed_fraction=-result.fun))
    pd.DataFrame(rows).to_csv(ROOT/'subchannel.csv',index=False,float_format='%.12g')
if __name__=='__main__':
    main()

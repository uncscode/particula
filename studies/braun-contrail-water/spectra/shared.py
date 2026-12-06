# %% Test a shared conditional diameter distribution at each optical channel.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, hstack

from extract import ED, AEI

ROOT=Path(__file__).resolve().parent
COLORS=('blue','orange','green')
WATER=8.938
COEFF=917*np.pi/6*1e-18

class Shared:
    def __init__(self, frame, n, y_shift=None, diameter_scale=1.):
        self.n=n
        bins=frame[frame.color==COLORS[0]]
        sizes=np.array([np.geomspace(a,b,n+1) for a,b in zip(bins.lower_um,bins.upper_um)])*diameter_scale
        self.sizes=sizes.ravel()
        self.eq=hstack((block_diag([np.ones((1,n+1)) for _ in sizes]),
                        csr_matrix((len(sizes),1))),format='csr')
        self.rhs=np.ones(len(sizes))
        self.m2={};self.m3={};self.mass={}
        for i,c in enumerate(COLORS):
            w=frame.loc[frame.color==c,'number_fraction'].to_numpy()
            if y_shift is not None:
                w=w*10**(-y_shift[i]/41.25)
            w=w/w.sum()
            self.m2[c]=(w[:,None]*sizes**2).ravel()
            self.m3[c]=(w[:,None]*sizes**3).ravel()
            self.mass[c]=self.m3[c]*AEI[c]*COEFF

    def solve(self,tol,mode,loose_color=None):
        constraints=[];rhs=[]
        for c in COLORS:
            if c!=loose_color:
                constraints.append(np.r_[self.m3[c]-(ED[c]+tol)*self.m2[c],0.]);rhs.append(0.)
                constraints.append(np.r_[(ED[c]-tol)*self.m2[c]-self.m3[c],0.]);rhs.append(0.)
            if mode=='close':
                constraints.append(np.r_[self.mass[c],0.]);rhs.append(WATER)
            if mode=='minimax':
                constraints.append(np.r_[self.mass[c],-1.]);rhs.append(0.)
        z=np.zeros(self.eq.shape[1])
        if mode=='minimax':
            z[-1]=1.
        elif mode in COLORS:
            z[:-1]=self.mass[mode]
        return linprog(z,A_ub=csr_matrix(np.array(constraints)),b_ub=rhs,
                    A_eq=self.eq,b_eq=self.rhs,bounds=(0,None),method='highs',
                    options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})

    def tolerance(self, mode):
        lo,hi=0,1.
        if self.solve(lo,mode).success:
            return 0.
        assert self.solve(hi,mode).success
        for _ in range(24):
            mid=(lo+hi)/2
            if self.solve(mid,mode).success:
                hi=mid
            else:
                lo=mid
        return hi

    def summary(self,solution):
        x=solution.x[:-1]
        return {f'{c}_mass':x@self.mass[c] for c in COLORS} | {
                f'{c}_D32':(x@self.m3[c])/(x@self.m2[c]) for c in COLORS}

def main():
    frame=pd.read_csv(ROOT/'bins.csv')
    rows=[];profiles=[]
    for n in (8,32,128):
        problem=Shared(frame,n)
        for mode in ('free','close'):
            tol=problem.tolerance(mode)
            result=problem.solve(tol+1e-7,mode)
            rows.append(dict(n=n,mode='minimum tolerance '+mode,tolerance_um=tol,
                             feasible=result.success,**problem.summary(result)))
        for mode in ('free','close','minimax','orange'):
            for tol in (0.,.05,.1,.15,.2):
                result=problem.solve(tol,mode)
                rows.append(dict(n=n,mode=mode,tolerance_um=tol,feasible=result.success,
                                 **(problem.summary(result) if result.success else {})))
                if result.success and n==128 and tol==.05 and mode in ('minimax','orange'):
                    x=result.x[:-1]
                    j=np.repeat(np.arange(len(problem.rhs)),n+1)
                    profiles.extend(dict(mode=mode,bin_index=k,diameter_um=d,conditional_fraction=p)
                        for k,d,p in zip(j,problem.sizes,x) if p>1e-11)
    pd.DataFrame(rows).to_csv(ROOT/'shared.csv',index=False,float_format='%.10g')
    if profiles:
        pd.DataFrame(profiles).to_csv(ROOT/'shared_profiles.csv',index=False,float_format='%.12g')

if __name__=='__main__':
    main()

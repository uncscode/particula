# %% Targeted digitization stress for the proposed common response.
from pathlib import Path
import numpy as np
import pandas as pd
from shared import Shared, COLORS, ED

ROOT=Path(__file__).resolve().parent

def main():
    frame=pd.read_csv(ROOT/'bins.csv')
    blue=frame[frame.color=='blue']
    centers=np.sqrt(blue.lower_um.to_numpy()*blue.upper_um.to_numpy())
    # The nominal fit undershoots blue D32 and overshoots orange and green.
    # Move large bins up in blue and down in orange and green, reversing the
    # sign below each color's ED. A positive pixel offset reduces density.
    direction=np.stack([np.sign(centers-ED[c])*(-1 if c=='blue' else 1) for c in COLORS])
    rows=[];profiles=[]
    for n in [32,128]:
        def run(a,mode):
            prob=Shared(frame,n,y_shift=a*direction)
            return prob,prob.solve(.05,mode)
        for mode in ('free','close'):
            # Feasibility need not be monotone over large shifts. Locate the
            # first successful coarse interval, then refine its lower boundary.
            coarse=np.arange(0.,4.01,.125)
            good=[a for a in coarse if run(a,mode)[1].success]
            if not good:
                rows.append(dict(n=n,mode=mode,pixels=4.,feasible=False))
                continue
            hi=good[0]
            lo=max(0.,hi-.125)
            for _ in range(24):
                mid=(hi+lo)/2
                if run(mid,mode)[1].success:
                    hi=mid
                else:
                    lo=mid
            for a in [hi+1e-5,2.,4.]:
                prob,sol=run(a,mode)
                rows.append(dict(n=n,mode=mode,pixels=a,feasible=sol.success,
                        **(prob.summary(sol) if sol.success else {})))
                if n==128 and a==2. and mode=='close' and sol.success:
                    # Exhibit a witness strictly inside the printed rounding
                    # bands, independent of tie handling at *.05.
                    sol=prob.solve(.04,mode)
                    assert sol.success
                    rows.append(dict(n=n,mode='interior close',pixels=a,feasible=True,
                                     **prob.summary(sol)))
                    j=np.repeat(np.arange(len(prob.rhs)),n+1)
                    profiles.extend(dict(bin_index=k,diameter_um=d,conditional_fraction=p)
                       for k,d,p in zip(j,prob.sizes,sol.x[:-1]) if p>1e-11)
    pd.DataFrame(rows).to_csv(ROOT/'shared-reading.csv',index=False,float_format='%.12g')
    if profiles:
        pd.DataFrame(profiles).to_csv(ROOT/'shared-reading-profile.csv',index=False,float_format='%.12g')
if __name__=='__main__':
    main()

"""Does a finer *signal* histogram constrain total ice for a given history?"""
import numpy as np
import pandas as pd
from scipy.special import ndtr
from refit import HERE, Operator, Fit, BROAD, EDGES, load_parcels

def main():
    meta,blocks=load_parcels()
    op=Operator("water",blocks)
    X=op.project(subdivisions=256,native_moments=True)
    fit=Fit(meta,X,"exact")
    low,high=fit.solve("low"),fit.solve("high")
    middle=fit.solve(pinned=.5*(low+high)@meta.frozen_water)
    source={"low":low,"middle":middle,"high":high}
    first,last=[np.argmin(np.abs(op.edges-x)) for x in EDGES[BROAD:BROAD+2]]
    out=[]
    for k in (3,8,16,32):
        cuts=np.linspace(op.cuts[first],op.cuts[last],k+1)
        seg=op.W@np.diff(ndtr((cuts[None,:]-op.axis[:,None])/.05))
        np.testing.assert_allclose(seg.sum(1), X[:,BROAD],rtol=1e-8,atol=1e-10)
        for name,w in source.items():
            v=w@seg
            p=v/v.sum()
            C=seg-X[:,BROAD,None]*p
            # Total broad-channel probability sums to one. Drop redundant last
            # constraint. Two-sided numerical tolerance below 1 in 10 million
            # broad-channel counts avoids degenerate equality pivots at zero.
            test=Fit(meta,X,"exact")
            cut_rows=np.pad(C[:,:-1].T,((0,0),(0,20)))
            rhs=np.zeros(len(cut_rows))
            scale=1e-7
            for sign in (-1.,1.):
                relax=np.pad(scale*X[:,BROAD],(0,20))
                test.A=np.vstack((test.A,sign*cut_rows-relax))
                test.b=np.r_[test.b,rhs]
            for bound in ("low","high"):
                sol=test.solve(bound)
                if sol is None: raise RuntimeError(f"No witness for {k} {name} {bound}")
                replay=sol@seg
                diff=np.max(abs(replay/replay.sum()-p))
                assert diff<4e-6,(diff,k,name)
                out.append((name,k,bound,sol@meta.frozen_water,diff))
    pd.DataFrame(out,columns=["simulated_histogram","amplitude_bins","bound","ice_kg_per_equiv_kg","max_conditional_fraction_difference"]).to_csv(
          HERE/"raw-histogram-profiles.csv",index=False,float_format="%.12g")

if __name__=="__main__":
    main()

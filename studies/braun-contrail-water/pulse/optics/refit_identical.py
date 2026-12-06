"""Require a shared detector histogram in addition to the same pulse split."""
import numpy as np
import pandas as pd
from refit import HERE,INDEX,BROAD,Operator,load_parcels,Fit,metric,save

def main():
    m,b=load_parcels();X=Operator("water",b).project(subdivisions=256,native_moments=True)
    saved=pd.read_csv(HERE/'refit-native-members.csv')
    lookup=pd.MultiIndex.from_frame(m[['bank','template_id']])
    rows=[];members=[]
    for label,g in saved.groupby('case',sort=False):
        indices=lookup.get_indexer(pd.MultiIndex.from_frame(g[['bank','template_id']]))
        w0=np.zeros(len(m));w0[indices]=g.source_fraction;assert min(indices)>=0
        w0/=w0.sum();v=w0@X;q=v[23]/v[BROAD]
        hist=v[:20]/v[:20].sum()
        f=Fit(m,X,'exact')
        split=np.r_[X[:,23]-q*X[:,BROAD],np.zeros(20)]
        f.eq=np.vstack([f.eq,split])
        f.b_eq=np.r_[f.b_eq,0.]
        # Match all channel fractions including zero bins to 1e-7 absolute.
        # Small bands acknowledge serialization/pulse table interpolation.
        tol=1e-7
        A=np.column_stack((X[:,:20].T/INDEX,np.zeros((20,20))))
        f.A=np.vstack((f.A,A,-A));f.b=np.r_[f.b,hist+tol,-hist+tol]
        for side in ('low','high'):
            w=f.solve(side)
            if w is None: raise ValueError(f'Anchor known feasible: {label} {side}')
            z=metric(w,X,m);pred=w@X
            dx=max(abs(pred[:20]/pred[:20].sum()-hist))
            assert dx<tol+1e-8 and abs(z['fraction_ge2']-q)<1e-7
            rows.append(dict(anchor=label,extremum=side,max_bin_fraction_difference=dx,**z))
            for i in np.flatnonzero(w>1e-10):
                a=m.iloc[i]
                members.append(dict(anchor=label,extremum=side,bank=a.bank,template_id=a.template_id,source_fraction=w[i]))
    save('native-shared-histogram',rows);save('native-shared-histogram-members',members)
if __name__=='__main__':
    main()

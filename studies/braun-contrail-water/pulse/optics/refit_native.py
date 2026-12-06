"""Reconstruct indicated D32 using the twenty native CAS pulse channels."""
from refit import (np,pd,HERE,EDGES,INDEX,TARGET,BROAD,Operator,Fit,
                   load_parcels,metric,save)


def main():
    m,blocks=load_parcels()
    o=Operator("water",blocks)
    results=[];members=[];channels=[];held=[];profiles=[];profile_members=[]
    for quad in (64,128,256):
        X=o.project(subdivisions=quad,native_moments=True)
        f=Fit(m,X,'exact')
        low=f.solve('low');high=f.solve('high')
        if low is None or high is None:
            raise RuntimeError("No mixture meets nominal fit constraints")
        mid=f.solve(pinned=.5*((low+high)@m.frozen_water))
        solutions={'low':low,'middle':mid,'high':high}
        for case,w in solutions.items():
            id=dict(calibration='water',rounded_D32=True,case=case)
            z=metric(w,X,m)
            assert abs(z['optical_D32']-2.8)<1e-8
            results.append(dict(**id,subdivisions=quad,**z))
            if quad!=256:continue
            v=w@X
            for j in range(20):
                channels.append(dict(**id,lower_um=EDGES[j],upper_um=EDGES[j+1],
                                    observed=TARGET[j],predicted=v[j]/v[:20].sum(),
                                    predicted_per_kg=v[j]*1e15))
            for i in np.flatnonzero(w>1e-10):
                a=m.iloc[i];h=X[i,BROAD]
                members.append(dict(**id,bank=a.bank,template_id=a.template_id,source_fraction=w[i],
                          family=a.family,age_s=a.age_s,dilution_scale=a.dilution_scale,early_RHi_pct=100*a.early_rhi,
                          ambient_RHi_pct=100*a.ambient_rhi,seed_cm3=a.seed_cm3,
                          broad_count_per_kg=h*1e15,below1p5_per_kg=(h-X[i,22])*1e15,
                          between1p5and2_per_kg=(X[i,22]-X[i,23])*1e15,ge2_per_kg=X[i,23]*1e15))
        if quad==256:
            for anchor,original in solutions.items():
                q=metric(original,X,m)['fraction_ge2']
                gated=Fit(m,X,'exact')
                gated.eq=np.vstack((gated.eq,np.r_[X[:,23]-q*X[:,BROAD],np.zeros(20)]))
                gated.b_eq=np.r_[gated.b_eq,0.]
                for objective in ['low','high']:
                    w=gated.solve(objective)
                    if w is None: raise RuntimeError('Anchor known feasible')
                    vals=metric(w,X,m)
                    assert abs(vals['fraction_ge2']-q)<1e-7
                    profiles.append(dict(anchor=anchor,extremum=objective,**vals))
                    for i in np.flatnonzero(w>1e-10):
                        a=m.iloc[i]
                        profile_members.append(dict(anchor=anchor,extremum=objective,bank=a.bank,
                                                    template_id=a.template_id,source_fraction=w[i]))
            for gain in [.9,1.,1.1]:
                for noise in [.02,.05,.1]:
                    Z=X if (gain,noise)==(1.,.05) else o.project(gain,noise,256,True)
                    for case,w in solutions.items():
                        held.append(dict(calibration='water',rounded_D32=True,case=case,
                                       signal_gain=gain,signal_log_sd=noise,**metric(w,Z,m)))
    for name,rows in [('native-summary',results),('native-members',members),
                      ('native-channels',channels),('native-sensitivity',held),('native-profiles',profiles),('native-profile-members',profile_members)]:
        save(name,rows)
if __name__=='__main__':
    main()

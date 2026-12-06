# %% Numerical qualification and native mass audit on forward trajectories.
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import json
from run import HERE,grid,run,build,FAMILIES,OBS
import particula as par

def metrics(a,b,aa,bb):
    values={}
    for name in ['ice_detected_count_per_kg','ice_kg','d32_um','max_RHw']:
        base=a[name].to_numpy();other=b[name].to_numpy()
        nonnegligible=np.maximum(base,other)>({'ice_detected_count_per_kg':1e13,'ice_kg':.1,'d32_um':.5,'max_RHw':0}[name])
        values[name+'_max_abs']=np.max(np.abs(base-other))
        values[name+'_max_rel_active']=np.max(np.abs(base[nonnegligible]-other[nonnegligible])/np.maximum(base[nonnegligible],other[nonnegligible]))
    return values

def main():
    cases=grid('refine')
    results=[];oracles=[]
    for backend,bins,steps in [('cuda',64,1024),('cuda',64,2048),('cpu',64,2048),('cuda',64,4096),
                              ('cuda',128,4096),('cuda',256,8192)]:
        f,arrays,stat=run(cases,bins,steps,backend)
        oracles.append((f,arrays))
        if len(oracles)>1:
            prev,previous=oracles[-2]
            results.append(dict(current=f'{backend}-{bins}-{steps}',prior=last,**stat,
                                **metrics(f,prev,arrays,previous)))
        last=f'{backend}-{bins}-{steps}'
    # Production vs high-order size/time discretization over all 72 challenged histories.
    f,arr=oracles[1];fine,fin=oracles[-1]
    results.append(dict(current='cuda-256-8192',prior='cuda-64-2048',**metrics(f,fine,arr,fin)))
    pd.DataFrame(results).to_csv(HERE/'refinement.csv',index=False,float_format='%.12g')
    scales=[.5,1.,1.1,1.5,2.,2.83,5.05,10,20,50]
    histrows=[]
    for i in range(len(f)):
        def hist(a):
            return np.histogram(a['ice_diameter_um'][i],scales,weights=a['ice_count_per_kg'][i])[0]
        lo,hi=hist(arr),hist(fin)
        for j in range(len(lo)):
            histrows.append([i,scales[j],scales[j+1],lo[j],hi[j]])
    pd.DataFrame(histrows,columns=['case','lower_um','upper_um','production_number','refined_number']).to_csv(HERE/'bin-refinement.csv',index=False,float_format='%.10g')
    # Native Particula represents ice-equivalent shell radii. Geometric diameter
    # includes a dry nucleus, whose volume must be removed from water inventory.
    native=[]
    for i,row in f.iterrows():
        rad=np.cbrt(np.maximum(0.,arr['ice_diameter_um'][i]**3-arr['dry_diameter_um'][i]**3))*.5e-6
        use=(rad>0)&(arr['ice_count_per_kg'][i]>0)
        if use.any():
            state=par.particles.create_particle_data_from_radii(radii=rad[use],population=arr['ice_count_per_kg'][i,use],
                       distribution_type='discrete',density=917.,volume=row.parcel_volume_m3)
            got=state.species_mass_inventory.sum()
            np.testing.assert_allclose(got,row.ice_kg,rtol=3e-12,atol=1e-12)
            np.testing.assert_allclose(state.population.sum(),arr['ice_count_per_kg'][i,use].sum(),rtol=3e-15)
            native.append(dict(case=i,model_kg=row.ice_kg,particula_kg=got,abs_error_kg=abs(got-row.ice_kg)))
    pd.DataFrame(native).to_csv(HERE/'native-oracles.csv',index=False,float_format='%.13g')
    print(pd.DataFrame(results)[['current','prior','ice_detected_count_per_kg_max_rel_active','ice_kg_max_rel_active','d32_um_max_abs']].to_string(index=False))
    print(len(native),'Particula inventories',max(r['abs_error_kg'] for r in native))
if __name__=='__main__': main()

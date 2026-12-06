# %%
"""What direct optical measurement could discriminate admissible water budgets?"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,vstack
from particula.optics import OpticalConfig, particle_optics, population_optics
from particula.particles import create_particle_data_from_radii
from study import OUT, RHO, FUEL_WATER, save

sys.path.insert(0,str(OUT.parent/'spectra'))
from moments import build_problem, COEFF

def optics(d_um, index, wavelength):
    # A unit population per size supplies the exact single-particle responses.
    p=create_particle_data_from_radii(radii=d_um*0.5e-6,population=np.ones(len(d_um)),
        density=RHO,distribution_type='discrete',volume=1.)
    cfg=OpticalConfig([wavelength*1e-9],particle_index=complex(index,0))
    _,cross=particle_optics(p,cfg)
    ext=cross.extinction[0,0]
    np.testing.assert_allclose(ext,cross.scattering[0,0]+cross.absorption[0,0],rtol=1e-10,atol=1e-24)
    return ext*1e12

def orange():
    all_bins=pd.read_csv(OUT.parent/'spectra/bins.csv')
    frame=all_bins[all_bins.color=='orange']
    aei=frame.aei_per_kg.iloc[0]
    rows=[]
    for scenario in ['ink','overlap']:
        for res in [32,128]:
            _,d,s,A,b,E=build_problem(frame,all_bins,scenario,res)
            eu=csr_matrix(np.r_[s*d**2*(d-2.85),0])
            el=csr_matrix(np.r_[s*d**2*(2.75-d),0])
            for scale,idx in [(1,1.31),(.9,1.30),(.9,1.32),(1.1,1.30),(1.1,1.32)]:
                mass=np.r_[s*(scale*d)**3*COEFF*aei,0.]
                resp=optics(scale*d,idx,550)
                c=np.r_[s*resp,0.]
                for name,mult,direction in [('closes',1.,1),('>=1.25x',1.25,-1),('>=1.5x',1.5,-1),('>=2x',2.,-1)]:
                    AA=vstack([A,eu,el,csr_matrix(direction*mass)])
                    bb=np.r_[b,0.,0.,direction*FUEL_WATER*mult]
                    row=dict(scenario=scenario,resolution=res,physical_size_scale=scale,index=idx,water_case=name)
                    for key,sign in [('min_um2',1),('max_um2',-1)]:
                        sol=linprog(sign*c,A_ub=AA,b_ub=bb,A_eq=E,b_eq=[1.],bounds=(0,None),method='highs')
                        if sol.success:
                            assert abs(s@sol.x[:-1]-1)<1e-6
                            row[key]=c@sol.x
                        elif sol.status==2:
                            row[key]=None
                        else:
                            raise RuntimeError(sol.message)
                    rows.append(row)
    save('orange-optics.csv',rows)

def paired():
    rows=[]
    for r in pd.read_csv(OUT/'paired-spectra.csv').itertuples():
        diam=np.array([r.small,r.large])
        p=np.array([1-r.tail,r.tail])
        for wl in [450,550,650]:
            for n in [1.30,1.31,1.32]:
                cross=optics(diam,n,wl)
                cross_mean=p@cross
                state=create_particle_data_from_radii(radii=.5e-6*diam,population=p*1.e8,
                    density=RHO,distribution_type='discrete',volume=1.)
                predicted=population_optics(state,OpticalConfig([wl*1e-9],particle_index=complex(n,0))).extinction[0,0]
                np.testing.assert_allclose(predicted,cross_mean*1e-4,rtol=1e-10)
                rows.append(dict(large_initial_um=r.large_initial_um,alpha=r.alpha,scenario=r.scenario,
                    wavelength_nm=wl,index=n,per_crystal_um2=cross_mean,
                    extinction_at_100_per_cm3_m_inv=predicted))
    save('paired-optics.csv',rows)

if __name__=='__main__':
    orange()
    paired()

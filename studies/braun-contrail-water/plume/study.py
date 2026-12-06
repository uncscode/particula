# %%
"""Post-formation FT5 ice inventory. Run with --pilot before the full grid."""
import argparse
import csv
import itertools
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import particula as par
import scipy
from scipy.integrate import solve_ivp
import warp as wp

OUT = Path(__file__).resolve().parent
FUEL_WATER = 8.938
RHO = 917.0
PRESSURE = 40000.
RV = 461.52
LS = 2.834e6
COUNT = 3.8e15
SPHERE_MASS = 4*np.pi/3*RHO*1e-18
HEAT_SCALE = LS/1005.
DIFF_SCALE = 2.11e-5*101325./PRESSURE
TRACER_SCALE = 109752./815000.
LS_RV = LS/RV


def ice_pressure(t):
    return np.exp(9.550426 - 5723.265/t + 3.53068*np.log(t) - 0.00728332*t)


def liquid_pressure(t):
    return np.exp(54.842763 - 6763.22/t - 4.210*np.log(t) + .000367*t
                  + np.tanh(.0415*(t-218.8))*(53.878 - 1331.22/t - 9.44523*np.log(t) + .014025*t))


def dry_ratio(e):
    return .62198*e/(PRESSURE-e)


def emitter_dry_mass(t_ex=321., rh_ex=.365):
    return FUEL_WATER/dry_ratio(rh_ex*liquid_pressure(t_ex))


def inventory(n, d):
    particles = par.particles.create_particle_data_from_radii(
        radii=np.atleast_1d(d)*.5e-6, population=np.atleast_1d(n),
        distribution_type="discrete", density=RHO, volume=1.)
    return float(particles.species_mass_inventory.sum())


def diameter(n,mass=FUEL_WATER):
    return (6*mass/(np.pi*RHO*n))**(1/3)*1e6


def reference():
    rows = []
    for tag, n, ends in [('dry',4.2e13,[1.9,2.8]),('humid',COUNT,[4.,4.1])]:
        for d in ends:
            mass = inventory(n,d)
            np.testing.assert_allclose(mass, n*np.pi*RHO/6*(d*1e-6)**3,rtol=1e-13)
            rows.append(dict(case=tag,n_per_kg=n,diameter_um=d,mass_kg_per_kg=mass,
                             percent_of_vapor=100*mass/FUEL_WATER,closure_d30_um=diameter(n)))
    save('reference.csv',rows)


def save(name, rows):
    with (OUT/name).open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


# %% Each element is one independent plume history. Radius squared is in µm².
# Modes: 0 finite mixed air + sensible and phase heat, 1 finite isothermal,
# 2 unlimited undisturbed ambient (no vapor depletion or plume heat).
@wp.func
def rate(y: wp.float64, t: wp.float64, inputs: wp.array2d(dtype=wp.float64), i: int):
    T=inputs[i,0]
    rh=inputs[i,1]
    scale=inputs[i,2]
    efficiency=inputs[i,3]
    n=inputs[i,4]
    mode=inputs[i,5]
    dry0=inputs[i,6]
    extemp=inputs[i,7]
    es0=inputs[i,8]
    f=scale*wp.float64(TRACER_SCALE)*wp.pow(wp.float64(100.)*t+wp.float64(.2),wp.float64(-1.23))
    mass=wp.float64(SPHERE_MASS)*n*y*wp.sqrt(y)
    dry=dry0/f
    temp=T
    if mode == wp.float64(0.):
        temp=T+f*(extemp-T)+wp.float64(HEAT_SCALE)*mass/dry
    es=wp.exp(wp.float64(9.550426)-wp.float64(5723.265)/temp+wp.float64(3.53068)*wp.log(temp)-wp.float64(.00728332)*temp)
    supersat=rh-wp.float64(1.)
    if mode < wp.float64(2.):
        qamb=wp.float64(.62198)*rh*es0/(wp.float64(PRESSURE)-rh*es0)
        q=qamb*(wp.float64(1.)-f)+(wp.float64(FUEL_WATER)-mass)/dry
        supersat=wp.float64(PRESSURE)*q/(wp.float64(.62198)+q)/es-wp.float64(1.)
    diff=wp.float64(DIFF_SCALE)*wp.pow(temp/wp.float64(273.15),wp.float64(1.94))
    thermal=wp.float64(LS)/ (wp.float64(.0205)*temp)*(wp.float64(LS_RV)/temp-wp.float64(1.))
    growth=wp.float64(1.)/(wp.float64(RHO)*(wp.float64(RV)*temp/(diff*es)+thermal))
    return wp.float64(2.e12)*growth*efficiency*supersat


@wp.kernel
def trajectory(inputs: wp.array2d(dtype=wp.float64), steps: int, output: wp.array(dtype=wp.float64)):
    i=wp.tid()
    y=inputs[i,9]
    start=wp.float64(.12)
    dt=(inputs[i,10]-start)/wp.float64(steps)
    for j in range(steps):
        if y>wp.float64(0.):
            t=start+wp.float64(j)*dt
            half=wp.max(wp.float64(0.),y+wp.float64(.5)*dt*rate(y,t,inputs,i))
            y=wp.max(wp.float64(0.),y+dt*rate(half,t+wp.float64(.5)*dt,inputs,i))
    output[i]=wp.float64(2.)*wp.sqrt(y)


def design(pilot):
    grid=([230.5],[1.03],[1.],[1.],[1.],[0,1,2],[50,400,1500]) if pilot else (
        [229.5,230.5,231.5],[.44,.91,.97,1.,1.03,1.06,1.12,1.20,1.30,1.45],
        [.1,.3,1.],[.3,1.],[.5,1.,2.],[0,1,2],[50,100,250,400,750,1500])
    cases=[]
    for temp,rh,scale,eff,nscale,mode,x in itertools.product(*grid):
        n=COUNT*nscale
        cases.append([temp,rh,scale,eff,n,mode,emitter_dry_mass(),321.,ice_pressure(temp),
                      (diameter(n)/2)**2,x/100])
    return np.asarray(cases,dtype=np.float64)


def batch(cases,steps,device):
    data=wp.array(cases,dtype=wp.float64,device=device)
    out=wp.empty(len(cases),dtype=wp.float64,device=device)
    wp.launch(trajectory,dim=len(cases),inputs=[data,steps,out],device=device)
    return out.numpy()


def oracle(row):
    temp,rh,scale,eff,n,mode,m0,tex,es0,y0,end=row
    def rhs(t,vec):
        y=max(vec[0],0.)
        mass=4*np.pi/3*RHO*1.e-18*n*y**1.5
        f=scale*109752/815000*(100*t+.2)**-1.23
        dry=m0/f
        T=temp+f*(tex-temp)+LS/1005*mass/dry if mode==0 else temp
        es=ice_pressure(T)
        q=dry_ratio(rh*es0)*(1-f)+(FUEL_WATER-mass)/dry
        s=(PRESSURE*q/(.62198+q)/es-1) if mode<2 else rh-1
        diff=2.11e-5*101325/PRESSURE*(T/273.15)**1.94
        g=1/(RHO*(RV*T/(es*diff)+LS/(.0205*T)*(LS/(RV*T)-1)))
        return [2e12*g*s*eff]
    def empty(t,vec):
        return vec[0]
    empty.terminal=True
    empty.direction=-1
    sol=solve_ivp(rhs,(.12,end),[y0],rtol=1e-9,atol=1e-10,events=empty)
    assert sol.success
    return 0. if len(sol.t_events[0]) else float(2*np.sqrt(sol.y[0,-1]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    wp.config.kernel_cache_dir=os.environ.get('WARP_CACHE_PATH','/tmp/braun-contrail-warp')
    wp.init()
    device=wp.get_device('cuda:0')
    reference()
    rows=design(args.pilot)
    start=time.perf_counter()
    for backend in ['cpu',device]:
        batch(rows[:9],1024,backend)
    timing={}
    for backend in ['cpu',device]:
        times=[]
        for _ in range(3):
            before=time.perf_counter()
            batch(rows[:len(rows)],1024,backend)
            times.append(time.perf_counter()-before)
        timing[str(backend)]=times
    steps=1024
    coarse=batch(rows,steps,device)
    final=batch(rows,2*steps,device)
    target=np.linspace(0,len(rows)-1,min(len(rows),85),dtype=int)
    independent=np.array([oracle(row) for row in rows[target]])
    delta=float(np.max(abs(final[target]-independent)))
    assert delta<.003 and np.max(abs(final-coarse))<.006 and np.all(np.isfinite(final))
    label='pilot' if args.pilot else 'grid'
    if not args.pilot:
        headers=['T_K','ambient_RHi','tracer_fraction_of_centerline','uptake_scale','AEI_kg_inv','model','emitter_dry_mass_kg','exhaust_T_K','ambient_ice_Pa','initial_radius_squared_um2','age_s','D30_um','ice_kg_per_kg','refinement_delta_um']
        mass=rows[:,4]*np.pi*RHO/6*(final*1.e-6)**3
        np.savetxt(OUT/'grid.csv.gz',np.column_stack((rows,final,mass,final-coarse)),fmt='%.10g',delimiter=',',header=','.join(headers),comments='')
    else:
        np.savetxt(OUT/'pilot.csv',np.column_stack((rows[:,5],rows[:,10],coarse,final,independent)),delimiter=',',header='model,age_s,coarse_um,fine_um,oracle_um',comments='')
    metadata=dict(device=device.name,warp=wp.__version__,python=platform.python_version(),particula=par.__version__,
        source=par.__file__,numpy=np.__version__,scipy=scipy.__version__,rows=len(rows),cuda_grid_executions=2*len(rows),oracle_checks=len(target),
        grid_steps=[steps,2*steps],max_refinement_um=float(np.max(abs(final-coarse))),max_oracle_um=delta,
        warm_timing_seconds=timing,timing_batch_rows=len(rows),seconds_including_setup_and_checks=time.perf_counter()-start)
    (OUT/(label+'.json')).write_text(json.dumps(metadata,indent=2)+'\n')
    print(metadata)


if __name__=='__main__':
    main()

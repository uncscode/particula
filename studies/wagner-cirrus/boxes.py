# %% Prescribed 228 K vapor supply and a population of ice-growth cohorts.
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import json
import time
import sys

import numpy as np
import particula as par
import warp as wp
from analysis import load, smooth, save_csv, PACKET

T=228.
RV=461.5
RHO=917.
ES=np.exp(9.550426-5723.265/T+3.53068*np.log(T)-.00728332*T)
SAT=ES/(RV*T)
D=2.11e-5*(T/273.15)**1.94*(101325/30000)
K=.0205
LS=2.834e6
G=1/(RHO/(D*SAT)+RHO*LS/(K*T)*(LS/(RV*T)-1))
VTH=np.sqrt(8*RV*T/np.pi)
END=1.31774
NAMES=['dried','compact','random-flat','random-rising']

@wp.kernel
def advance(weights:wp.array2d(dtype=wp.float64), thresholds:wp.array(dtype=wp.float64),
            states:wp.array(dtype=int), abundance:wp.array(dtype=wp.float64),
            duration:wp.array(dtype=wp.float64), length:wp.array(dtype=wp.float64),
            growth:wp.array(dtype=wp.float64), dry:wp.float64, sat:wp.float64,
            endpoints:wp.array(dtype=wp.float64), seed_num:wp.array(dtype=wp.float64),
            seed_radius:wp.array(dtype=wp.float64), steps:int, radii:wp.array2d(dtype=wp.float64),
            result:wp.array2d(dtype=wp.float64)):
    box=wp.tid()
    vap=sat
    peak=wp.float64(1.)
    end=endpoints[box]
    old_radius=seed_radius[box]
    added=sat*(end-wp.float64(1.))/wp.float64(steps)
    dt=duration[box]/wp.float64(steps)
    dry3=dry*dry*dry
    active=int(0)
    for j in range(steps):
        vap+=added
        saturation=vap/sat
        peak=wp.max(peak,saturation)
        while active<thresholds.shape[0]:
            if thresholds[active]>peak:
                break
            radii[box,active]=dry
            active+=1
        loss=wp.float64(0.)
        for k in range(active):
            r=radii[box,k]
            shifted=r+length[box]
            radius=wp.sqrt(shifted*shifted+wp.float64(2.)*growth[box]*dt*(saturation-wp.float64(1.)))-length[box]
            radius=wp.max(dry,radius)
            loss+=weights[states[box],k]*((radius-r)*(radius*radius+radius*r+r*r))
            radii[box,k]=radius
        if seed_num[box]>wp.float64(0.):
            shifted_old=old_radius+length[box]
            grown=wp.sqrt(shifted_old*shifted_old+wp.float64(2.)*growth[box]*dt*(saturation-wp.float64(1.)))-length[box]
            delta_old=(grown-old_radius)*(grown*grown+grown*old_radius+old_radius*old_radius)
            vap-=seed_num[box]*wp.float64(1000.*4.*3.141592653589793/3.*917.)*delta_old
            old_radius=grown
        vap-=loss*abundance[box]*wp.float64(1000.*4.*3.141592653589793/3.*917.)
    ice=wp.float64(0.)
    count=wp.float64(0.)
    for k in range(active):
        r=radii[box,k]
        w=weights[states[box],k]
        count+=w
        ice+=w*(r*r*r-dry3)
    ice*=abundance[box]*wp.float64(1000.*4.*3.141592653589793/3.*917.)
    result[box,0]=peak
    result[box,1]=count*abundance[box]
    result[box,2]=ice
    result[box,3]=vap
    initial=seed_radius[box]
    seed_growth=seed_num[box]*wp.float64(1000.*4.*3.141592653589793/3.*917.)*(old_radius-initial)*(old_radius*old_radius+old_radius*initial+initial*initial)
    result[box,4]=ice+seed_growth+vap-sat*end
    result[box,5]=seed_growth

def source_radii():
    d,density=np.loadtxt(PACKET/'size.csv',delimiter=',',skiprows=1).T
    bins=density*np.gradient(np.log10(d))
    take=d>160
    pop=par.particles.create_particle_data_from_radii(radii=d[take]*.5e-9,
        population=100*bins[take]/bins[take].sum(),volume=.001,
        distribution_type='discrete',density=2000.)
    weights=pop.population[0]/pop.population.sum()
    assert np.isclose(pop.slot_concentration_density.sum()/1000,100)
    radius=(3*pop.masses[0,:,0]/(4*np.pi*2000.))**(1/3)
    return float(np.interp(.5,np.cumsum(weights)-.5*weights,radius))

def spectra(n,out):
    data=load()
    q=json.loads((out/'bounds.json').read_text())['central_fit_q']
    edges=np.linspace(1.,END,n+1)
    curves={k:np.where(edges<v[0,0],0.,smooth(v,edges)) for k,v in data.items()}
    bare=curves['bare']; b=data['bare']
    rising=bare+(1-b[-1,3])*np.maximum(edges-b[-1,0],0)/(END-b[-1,0])
    cdfs=[curves['dried'],curves['compact'],
          q*bare+(1-q)*curves['pristine'],q*rising+(1-q)*curves['pristine']]
    weights=np.array([np.diff(c) for c in cdfs]);assert weights.min()>=-1e-13
    return np.maximum(weights,0.),(edges[1:]+edges[:-1])*.5

def run(out,pilot,device):
    wp.init(); dev=wp.get_device(device)
    if device.startswith('cuda'):assert dev.is_cuda
    radius=source_radii()
    durations=[60.,600.,3600.] if pilot else [60.,180.,600.,1800.,3600.]
    amounts=[100.] if pilot else [1.,10.,100.,300.,1000.]
    cases=list(product(range(4),amounts,durations,[0.,1.] if pilot else [0.,.05,.2,1.]))
    state,num,dur,alpha=map(np.array,zip(*cases))
    lengths=4*G*RHO/(np.maximum(.001,alpha)*VTH*SAT)
    store=[];times=[]
    levels=[(32,128)] if pilot else [(64,256),(128,512),(256,1024)]
    for n,steps in levels:
        start=time.perf_counter()
        weights,th=spectra(n,out)
        arr=lambda x:wp.array(x,dtype=wp.float64,device=dev)
        result=wp.zeros((len(cases),6),dtype=wp.float64,device=dev)
        wp.launch(advance,len(cases),inputs=[arr(weights),arr(th),wp.array(state,dtype=int,device=dev),
                    arr(num),arr(dur),arr(lengths),arr(np.where(alpha>0,G,0.)),radius,SAT,arr(np.full(len(cases),END)),arr(np.zeros(len(cases))),arr(np.zeros(len(cases))),steps,
                    wp.zeros((len(cases),n),dtype=wp.float64,device=dev),result],device=dev)
        wp.synchronize_device(dev);ans=result.numpy()
        times.append(time.perf_counter()-start)
        assert np.isfinite(ans).all() and np.all(ans[:,3]/SAT>=1-1e-7)
        assert np.abs(ans[:,4]).max()<1e-10*SAT
        assert np.all(ans[:,1]<=num+1e-10) and np.all(ans[:,1]>=0)
        no=alpha==0
        assert np.max(np.abs(ans[no,1]-num[no]*weights.sum(axis=1)[state[no]]))<1e-10
        for (model,number,duration,alpha_case),(peak,count,ice,vapor,err,seed_ice) in zip(cases,ans):
            store.append(dict(model=NAMES[model],mineral_per_L=number,seconds=duration,alpha=alpha_case,
                cohorts=n,steps=steps,peak_Sice=peak,active_per_L=count,
                ice_mg_m3=ice*1e6,final_Sice=vapor/SAT,water_error_kg_m3=err))
    prefix='pilot' if pilot else 'boxes'
    save_csv(out/(prefix+'.csv'),store)
    info=dict(runs=len(store),device=str(dev.name),backend=str(dev),warp=wp.__version__,
              python=sys.version,source_version=par.__version__,source=par.__file__,
              radius_m=radius,growth_m2_s=G,vapor_kg_m3=SAT,levels=levels,seconds=times,
              max_water_error_kg_m3=max(abs(r['water_error_kg_m3']) for r in store),
              arrays_bytes_upper_per_level=[(len(cases)*(n+15)+5*n)*8 for n,steps in levels])
    (out/(prefix+'-run.json')).write_text(json.dumps(info,indent=2))
    print(info)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('output',type=Path);p.add_argument('--pilot',action='store_true')
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args();run(a.output,a.pilot,a.device)

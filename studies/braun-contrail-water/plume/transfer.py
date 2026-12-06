# %%
"""Two size classes with a common gas reservoir; explicit optical-size predictions."""
import json
import time
import os

import numpy as np
import warp as wp

from study import (OUT, PRESSURE, LS, RV, RHO, COUNT, FUEL_WATER, SPHERE_MASS, TRACER_SCALE, DIFF_SCALE, HEAT_SCALE, LS_RV,
                   emitter_dry_mass, ice_pressure, diameter, inventory, save)

@wp.kernel
def grow(cases: wp.array2d(dtype=wp.float64), steps: int, output: wp.array2d(dtype=wp.float64)):
    i=wp.tid()
    # Each input radius squared and output radius squared is in µm².
    ys=cases[i,0]
    yl=cases[i,1]
    minimum=ys
    tail=cases[i,2]
    end=cases[i,3]
    rh=cases[i,4]
    es0=cases[i,5]
    m0=cases[i,6]
    log_step=wp.log(end/wp.float64(.12))/wp.float64(steps)
    for j in range(steps):
        t=wp.float64(.12)*wp.exp(wp.float64(j)*log_step)
        delta=t*(wp.exp(log_step)-wp.float64(1.))
        f=wp.float64(TRACER_SCALE)*wp.pow(wp.float64(100.)*t+wp.float64(.2),wp.float64(-1.23))
        mass=wp.float64(SPHERE_MASS)*wp.float64(COUNT)*((wp.float64(1.)-tail)*ys*wp.sqrt(ys)+tail*yl*wp.sqrt(yl))
        dry=m0/f
        temp=wp.float64(230.5)+f*wp.float64(90.5)+wp.float64(HEAT_SCALE)*mass/dry
        es=wp.exp(wp.float64(9.550426)-wp.float64(5723.265)/temp+wp.float64(3.53068)*wp.log(temp)-wp.float64(.00728332)*temp)
        qa=wp.float64(.62198)*rh*es0/(wp.float64(PRESSURE)-rh*es0)
        q=qa*(wp.float64(1.)-f)+(wp.float64(FUEL_WATER)-mass)/dry
        s=wp.float64(PRESSURE)*q/(wp.float64(.62198)+q)/es-wp.float64(1.)
        dv=wp.float64(DIFF_SCALE)*wp.pow(temp/wp.float64(273.15),wp.float64(1.94))
        heat=wp.float64(LS)/(wp.float64(.0205)*temp)*(wp.float64(LS_RV)/temp-wp.float64(1.))
        dy=delta*wp.float64(2.e12)*s/(wp.float64(RHO)*(heat+wp.float64(RV)*temp/(es*dv)))
        if ys>wp.float64(0.):
            ys=wp.max(wp.float64(0.),ys+dy)
        if yl>wp.float64(0.):
            yl=wp.max(wp.float64(0.),yl+dy)
        minimum=wp.min(minimum,ys)
    output[i,0]=wp.float64(2.)*wp.sqrt(ys)
    output[i,1]=wp.float64(2.)*wp.sqrt(yl)
    output[i,2]=wp.float64(2.)*wp.sqrt(minimum)


def inputs(large, fraction, end, rh):
    avg=diameter(COUNT)**3
    tail=fraction*avg/large**3
    small=((1-fraction)*avg/(1-tail))**(1/3)
    return [(small/2)**2,(large/2)**2,tail,end,rh,ice_pressure(230.5),emitter_dry_mass()]


def moments(tail,ds,dl):
    m3=(1-tail)*ds**3+tail*dl**3
    return m3**(1/3),m3/((1-tail)*ds**2+tail*dl**2),tail*dl**3/m3


def run(inputs,steps):
    a=wp.array(inputs,dtype=wp.float64,device='cuda:0')
    out=wp.empty((len(inputs),3),dtype=wp.float64,device='cuda:0')
    wp.launch(grow,dim=len(inputs),inputs=[a,steps,out],device='cuda:0')
    return out.numpy()


def main():
    wp.config.kernel_cache_dir=os.environ.get('WARP_CACHE_PATH','/tmp/braun-contrail-warp')
    wp.init()
    stamp=time.perf_counter()
    cases=[(large,end,rh) for large in [4.,6.,10.,20.,30.,40.]
           for end in [.12,.5,4.,15.] for rh in [1.,1.03,1.12]]
    fractions=np.linspace(0,.97,195)
    records=[]
    for case in cases:
        large,end,rh=case
        records.extend(inputs(large,h,end,rh) for h in fractions)
    a=np.array(records)
    coarse=run(a,1024)
    fine=run(a,2048)
    errs=np.max(abs(coarse-fine),axis=1)
    worst=int(np.argmax(errs))
    print("Worst screening coarse/fine",cases[worst//len(fractions)], fractions[worst%len(fractions)],coarse[worst],fine[worst])
    print("Refinement percentiles",np.percentile(errs,[50,95,99,99.9,100]))
    rows=[]
    replay=[]
    for k,case in enumerate(cases):
        large,end,rh=case
        inds=np.arange(k*len(fractions),(k+1)*len(fractions))
        ds,dl,minsize=fine[inds].T
        d30,d32,tailmass=moments(a[inds,2],ds,dl)
        valid=(ds>=.5)&(dl<=50)&(minsize>=.5)
        crossing=np.flatnonzero(valid[:-1]&valid[1:]&(d32[:-1]<=4)&(d32[1:]>=4))
        if len(crossing)==0:
            continue
        j=crossing[0]
        h=np.interp(4.,d32[j:j+2],fractions[j:j+2])
        replay.append(inputs(large,h,end,rh))
        rows.append(dict(tail_initial_um=large,age_s=end,RHi=rh,tail_initial_mass_fraction=h))
    b=np.array(replay)
    checked=run(b,4096)
    confirmed_again=run(b,8192)
    check_delta=float(np.max(np.abs(checked-confirmed_again)))
    assert check_delta < .002
    print("Max retained diameter refinement",check_delta)
    for row,v,o in zip(rows,b,checked,strict=True):
        ds,dl,minsize=o
        tail=v[2]
        d30,d32,tailmass=moments(tail,ds,dl)
        mass=inventory(COUNT*np.array([1-tail,tail]),np.array([ds,dl]))
        initial=inventory(COUNT*np.array([1-tail,tail]),2*np.sqrt(v[:2]))
        assert abs(initial-FUEL_WATER)<1.e-10 and minsize>=.5 and abs(d32-4.)<.004
        row.update(tail_number_fraction=tail,D30_um=d30,D32_um=d32,ice_kg_per_kg=mass,
                   final_small_um=ds,final_large_um=dl,tail_final_mass_fraction=tailmass)
    save('size-transfer.csv',rows)
    checks=dict(device=wp.get_device('cuda:0').name,screen_cases=len(a),confirmed_cases=len(b),
                completed_trajectories=2*len(a)+2*len(b),confirmed_refinement_um=check_delta,steps=[1024,2048,4096,8192],
                max_refinement_um=float(np.max(abs(coarse-fine))),seconds=time.perf_counter()-stamp)
    (OUT/'transfer.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks)


if __name__=='__main__':
    main()

# %% Independent parcel histories for the Braun FT5 observations.
import argparse
import ctypes
import hashlib
import tempfile
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.special import ndtri

HERE=Path(__file__).resolve().parent
OUTPUT=['parcel_dry_air_kg','parcel_volume_m3','tracer_excess_ppbv','ice_kg','water_vapor_kg','liquid_kg',
        'release_N2O_kg','temperature_K','total_enthalpy_J','total_water_kg','min_vapor_kg','max_RHw',
        'min_temperature_K','max_liquid_kg','first_ice_s','last_ice_s','initial_dry_air_kg','outlet_volume_m3']
KEYS=['ambient_K','ambient_rhi','seed_cm3','dilution_scale','age_s','distance_m','outlet_K',
      'outlet_RHw','median_dry_nm','geometric_sigma','kappa','alpha','early_rhi','switch_fraction','core_length_m']
FAMILIES={'sparse':(1e7,30.,1.65,.10,1.),'dense':(1e8,30.,1.65,.10,1.),'coarse':(1e7,85.,1.85,.25,.35)}
OBS={'blue':(230.7,1.0388188,452.19098),'orange':(230.3,.9458513,1464.87145),'green':(230.7,1.022846,398.89221)}

def build(spectrum,family,offset=0,k_mult=1,dil=1,rel_age=1,dt=0):
    Ta,rh,x=OBS[spectrum]; seed,dd,sigma,k,a=FAMILIES[family]
    return dict(spectrum=spectrum,family=family,seed_cm3=seed,median_dry_nm=dd,geometric_sigma=sigma,
                alpha=a,kappa=k*k_mult,kappa_multiplier=k_mult,outlet_K=321.,outlet_RHw=.365,ambient_K=Ta+dt,
                ambient_rhi=rh+offset/100,rh_offset_pct=offset,temp_offset_K=dt,
                early_rhi=rh+offset/100,switch_fraction=0.,core_length_m=0.,dilution_scale=dil,relative_age=rel_age,distance_m=x,age_s=x/100*rel_age)

def grid(kind):
    if kind=='pilot': rows=[build(a,b) for a,b in itertools.product(OBS,FAMILIES)]
    elif kind=='bank':
        rows=[build(*t) for t in itertools.product(OBS,FAMILIES,[-10,-5,0,5,10],[.35,1],
                                                  [.25,.5,1.,1.5],[.8,1,1.2],[-.8,0,.8])]
    elif kind=='humidity':
        rows=[]
        for sp,fam,off,dil,age in itertools.product(OBS,FAMILIES,np.r_[np.arange(-10,10.01,.25),12,15,19],(.25,.5,1.),(.8,1,1.2)):
            row=build(sp,fam,off,1,dil,age)
            if row['ambient_rhi']<=1.2001: rows.append(row)
    elif kind=='history':
        rows=[]
        for sp,fam,early,stop,off,dil,age,core in itertools.product(OBS,['sparse','dense','coarse','low-loading','slow'],
               [1.08,1.14,1.20],[.30,.65,.85],[-5,0,3,6],[.25,.7,1.5],[.75,1.25],[0.,.6]):
            row=build(sp, fam if fam in FAMILIES else 'sparse',off,1,dil,age)
            if fam=='low-loading': row.update(seed_cm3=3.1e6)
            if fam=='slow': row.update(alpha=.10)
            row.update(family=fam,early_rhi=early,switch_fraction=stop,core_length_m=core)
            rows.append(row)
    elif kind=='tracks':
        rows=[]
        for f in FAMILIES:
            base=build('orange',f)
            for x in np.r_[0.,np.geomspace(.0005,base['distance_m'],189)]:
                rows.append(dict(base,distance_m=x,age_s=max(x,1.e-12)/100.))
    else:
        rows=[build(a,b,r,1,d,1,t) for a,b,r,d,t in itertools.product(OBS,FAMILIES,[-5,5],[.25,1.],[-.8,.8])]
    return pd.DataFrame(rows)

def run(frame,bins,steps,device):
    assert bins in (32,64,128,256)
    src=HERE/'parcel.cu'
    cache=Path(tempfile.gettempdir())/f'braun-ft5-parcels-{os.getuid()}'
    cache.mkdir(mode=0o700,exist_ok=True)
    cmd=(['nvcc','-arch='+os.environ.get('BRAUN_CUDA_ARCH','native'),'-O3','-shared','-Xcompiler=-fPIC'] if device=='cuda'
         else ['g++','-x','c++','-fopenmp','-O3','-shared','-fPIC'])
    compiler=shutil.which(cmd[0])
    if compiler is None:
        raise RuntimeError(f'Missing parcel compiler: {cmd[0]}')
    cmd[0]=str(Path(compiler).resolve())
    version=subprocess.check_output([cmd[0],'--version'])
    identity=json.dumps({'device':device,'command':cmd},sort_keys=True).encode()
    digest=hashlib.sha256(src.read_bytes()+b'\x00'+identity+b'\x00'+version).hexdigest()
    libpath=cache/f'{device}-{digest}.so'
    if not libpath.exists():
        with tempfile.TemporaryDirectory(dir=cache,prefix='compile-') as builddir:
            written=Path(builddir)/'parcel.so'
            subprocess.run(cmd+['-o',str(written),str(src)],check=True)
            os.replace(written,libpath)
    dll=ctypes.CDLL(str(libpath));fn=dll.run
    ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ptr,ptr,ptr];fn.restype=ctypes.c_int
    params=np.ascontiguousarray(frame[KEYS].values)
    q=ndtri((np.arange(bins)+.5)/bins)
    n=np.empty((len(frame),bins,5)); d=np.empty_like(n)
    out=np.empty((len(frame),len(OUTPUT)))
    then=time.monotonic()
    rc=fn(params,q,len(frame),bins,steps,n,d,out)
    if rc: raise RuntimeError(f'{device} parcel call returned {rc}')
    elapsed=time.monotonic()-then
    frame=frame.reset_index(drop=True).join(pd.DataFrame(out,columns=OUTPUT))
    dry=frame.median_dry_nm.values[:,None]*.001*np.exp(np.log(frame.geometric_sigma.values[:,None])*q)
    dry3=dry[:,:,None]**3
    frozen=n[:,:,:4];size=d[:,:,:4]
    observed=(size>=.5)&(size<=50)
    ice_mass=917*np.pi/6*1e-18*np.maximum(0.,size**3-dry3)*frozen
    m3=frozen*size**3*observed;m2=frozen*size**2*observed
    detected=np.sum(frozen*observed,axis=(1,2));m2sum=m2.sum((1,2));m3sum=m3.sum((1,2))
    frame['ice_detected_count_per_kg']=detected
    frame['detected_ice_kg']=np.sum(ice_mass*observed,axis=(1,2))
    frame['d30_um']=np.cbrt(np.divide(m3sum,detected,out=np.zeros_like(detected),where=detected>0))
    frame['d32_um']=np.divide(m3sum,m2sum,out=np.zeros_like(m3sum),where=m2sum>0)
    frame['RHw']= (frame.water_vapor_kg*461.52*frame.temperature_K/frame.parcel_volume_m3)/water_pressure(frame.temperature_K)
    residual=np.max(abs(ice_mass.sum((1,2))-frame.ice_kg))
    from_liquid=1000*np.pi/6*1e-18*np.maximum(0.,d[:,:,4]**3-dry**3)*n[:,:,4]
    liquid_residual=np.max(abs(from_liquid.sum(1)-frame.liquid_kg))
    frac=np.max(abs(n.sum((1,2))/(frame.seed_cm3*1e6*frame.outlet_volume_m3)-1))
    energy=(frame.parcel_dry_air_kg*1005+frame.water_vapor_kg*1850+frame.liquid_kg*4180+frame.ice_kg*2100)*(frame.temperature_K-273.15)+2.5008e6*frame.water_vapor_kg-333550*frame.ice_kg
    budget=np.max(abs(frame.ice_kg+frame.water_vapor_kg+frame.liquid_kg-frame.total_water_kg))
    energy_rel=np.max(abs((energy-frame.total_enthalpy_J)/np.maximum(abs(frame.total_enthalpy_J),1.)))
    assert residual<1e-7 and liquid_residual<1e-7 and frac<1e-10 and budget<1e-8 and energy_rel<1e-10
    assert np.isfinite(out).all() and np.isfinite(d).all() and np.all(n>=0) and frame.min_vapor_kg.min()>=0
    frame.insert(0,'template_id',np.arange(len(frame)))
    stats=dict(backend=device,trajectories=len(frame),steps=steps,bins=bins,freeze_intervals=4,
               integration_seconds=elapsed,maximum_ice_mass_residual_kg=residual,maximum_liquid_mass_residual_kg=liquid_residual,
               maximum_dry_seed_relative_error=frac,maximum_water_residual_kg=budget,maximum_enthalpy_relative_residual=energy_rel)
    fields={k:frame[k].to_numpy() for k in OUTPUT+['age_s']}
    return frame,dict(**fields,ice_diameter_um=size.reshape(len(frame),-1),ice_count_per_kg=frozen.reshape(len(frame),-1),
          dry_diameter_um=np.broadcast_to(dry[:,:,None],size.shape).reshape(len(frame),-1)),stats

def water_pressure(t):
    return np.exp(54.842763-6763.22/t-4.210*np.log(t)+.000367*t+np.tanh(.0415*(t-218.8))*(53.878-1331.22/t-9.44523*np.log(t)+.014025*t))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('kind',choices=['pilot','bank','tracks','refine','humidity','history'])
    a.add_argument('--device',default='cuda',choices=['cuda','cpu']);a.add_argument('--steps',type=int,default=1536)
    a.add_argument('--bins',type=int,default=64);a.add_argument('--prefix');a.add_argument('--only-csv',action='store_true')
    args=a.parse_args(); frame,arrays,stats=run(grid(args.kind),args.bins,args.steps,args.device)
    prefix=args.prefix or args.kind
    if args.kind in ('pilot','bank','refine','tracks'):
        # The original baseline files predate the two-stage humidity controls.
        # The initial and final ambient streams are identical in those cases.
        frame=frame.drop(columns=['early_rhi','switch_fraction','core_length_m'])
    frame.to_csv(HERE/f'{prefix}.csv',index=False,float_format='%.12g')
    if not args.only_csv: np.savez_compressed(HERE/f'{prefix}.npz',**arrays)
    (HERE/f'{prefix}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
    if args.kind=='pilot': print(frame[['spectrum','family','max_RHw','max_liquid_kg','first_ice_s','ice_detected_count_per_kg','ice_kg','d32_um']].to_string(index=False))

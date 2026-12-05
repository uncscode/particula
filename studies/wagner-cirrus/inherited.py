# %% Cross inherited ice and aerosol history under a matched vapor supply.
from argparse import ArgumentParser
from itertools import product
import json
import time
import numpy as np
import warp as wp
from scipy.integrate import solve_ivp
from boxes import (advance,load,smooth,save_csv,source_radii,SAT,G,RHO,VTH,Path)

def make_curves(n):
    d=load()
    cases=[];weights=[];peaks=[]
    # The horizontal offset is coherent within each scan. A selected dried
    # end point sets the common ice-free forcing of BOTH boxes in that pair.
    for hf,hc in product([-1,0,1],repeat=2):
        end=d['dried'][-1,[2,0,1][hf+1]]
        for vf,vc in [(-1,1),(0,0),(1,-1)]:
            for name,h,v in [('dried',hf,vf),('compact',hc,vc)]:
                data=d[name].copy()
                data[:,0]=data[:,[2,0,1][h+1]]
                data[:,3]+=v*data[:,4]
                edges=np.linspace(1.,end,n+1)
                cum=np.where(edges<data[0,0],0.,smooth(data,edges))
                assert edges[-1]<=data[-1,0]+1e-8
                weights.append(np.maximum(0,np.diff(cum)))
                cases.append((hf,hc,vf,vc,name));peaks.append(end)
    return cases,weights,peaks

def seed_oracle(duration,nseed,r0,alpha,end):
    length=4*G*RHO/(alpha*VTH*SAT)
    mass=nseed*1000*4*np.pi/3*RHO
    def ode(t,y):
        s,r=y; dr=G*(s-1)/(r+length)
        return [(end-1)/duration-mass*3*r*r*dr/SAT,dr]
    sol=solve_ivp(ode,[0,duration],[1,r0],rtol=1e-10,atol=[1e-12,1e-15],
                  dense_output=True)
    assert sol.success
    x=sol.sol(np.linspace(0,duration,10001))
    return x[0].max(),x[0,-1],mass*(x[1,-1]**3-r0**3)*1e6

def run(out):
    wp.init();dev=wp.get_device('cuda:0');assert dev.is_cuda
    radius=source_radii();allrows=[];times=[]
    for n,steps in [(128,1024),(256,2048),(512,4096)]:
        start=time.perf_counter()
        tags,ws,ends=make_curves(n)
        # Each end point gets a distinct threshold grid and a single batch.
        for end in sorted(set(ends)):
            chosen=np.where(np.array(ends)==end)[0]
            local=[tags[j] for j in chosen]
            curr=np.array(ws)[chosen]
            # Add a zero-mineral row to check independent seed-only integration.
            local.append((0,0,0,0,'oracle'));curr=np.vstack([curr,np.zeros(n)])
            conditions=[(i,ns,rs,duration) for i in range(len(local))
                        for duration in [600.,3600.]
                        for ns,rs in [(0.,20.),*product([1.,10.,100.,1000.],[10.,20.,40.])]]
            model,seed,seed_r,dur=map(np.array,zip(*conditions))
            edges=np.linspace(1.,end,n+1); th=(edges[1:]+edges[:-1])*.5
            arr=lambda x:wp.array(np.asarray(x),dtype=wp.float64,device=dev)
            m=len(conditions);ans=wp.zeros((m,6),dtype=wp.float64,device=dev)
            length=4*G*RHO/(VTH*SAT)
            wp.launch(advance,m,inputs=[arr(curr),arr(th),wp.array(model,dtype=int,device=dev),arr(np.full(m,100.)),
                arr(dur),arr(np.full(m,length)),arr(np.full(m,G)),radius,SAT,arr(np.full(m,end)),arr(seed),
                arr(seed_r*1e-6),steps,wp.zeros((m,n),dtype=wp.float64,device=dev),ans],device=dev)
            wp.synchronize_device(dev);res=ans.numpy()
            assert np.isfinite(res).all() and np.max(abs(res[:,4]))<1e-10*SAT
            assert np.min(res[:,3]/SAT)>=1-1e-8
            for (model,ns,rs,duration),(peak,count,ice,vap,err,old) in zip(conditions,res):
                hf,hc,vf,vc,name=local[model]
                allrows.append(dict(model=name,h_dried=hf,h_compact=hc,v_dried=vf,v_compact=vc,
                    inherited_per_L=ns,seed_radius_um=rs,seconds=duration,cohorts=n,steps=steps,end_no_ice=end,
                    peak_Sice=peak,new_per_L=count,new_ice_mg_m3=ice*1e6,inherited_growth_mg_m3=old*1e6,
                    final_Sice=vap/SAT,water_error_kg_m3=err))
        times.append(time.perf_counter()-start)
    save_csv(out/'inherited.csv',allrows)
    checks=[]
    for row in allrows:
        if row['model']!='oracle' or row['cohorts']!=512 or row['inherited_per_L']==0:continue
        ref=seed_oracle(row['seconds'],row['inherited_per_L'],row['seed_radius_um']*1e-6,1,row['end_no_ice'])
        checks.append(dict(end=row['end_no_ice'],seconds=row['seconds'],nseed=row['inherited_per_L'],
            radius_um=row['seed_radius_um'],peak_error=row['peak_Sice']-ref[0],final_error=row['final_Sice']-ref[1],
            seed_gain_error_mg_m3=row['inherited_growth_mg_m3']-ref[2]))
    save_csv(out/'seed-oracle.csv',checks)
    meta=dict(cuda_runs=len(allrows),cpu_oracles=len(checks),times_s=times,device=dev.name,
        max_water_residual=max(abs(r['water_error_kg_m3']) for r in allrows),max_oracle_peak_error=max(abs(r['peak_error']) for r in checks))
    (out/'inherited-run.json').write_text(json.dumps(meta,indent=2));print(meta)

if __name__=='__main__':
    ap=ArgumentParser();ap.add_argument('output',type=Path);run(ap.parse_args().output)

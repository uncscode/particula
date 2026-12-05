# %% Effective activation hazard and growing deposition cohorts.
from boxes import *
from scipy.optimize import isotonic_regression

@wp.kernel
def kinetic(fx:wp.array2d(dtype=wp.float64),which:wp.array(dtype=int),
            num_seeds:wp.array(dtype=wp.float64),durations:wp.array(dtype=wp.float64),
            susceptible:wp.array(dtype=wp.float64),dtau:wp.float64,
            end:wp.float64,sat:wp.float64,g:wp.float64,ell:wp.float64,dry:wp.float64,
            steps:int,rad:wp.array2d(dtype=wp.float64),weight:wp.array2d(dtype=wp.float64),
            result:wp.array2d(dtype=wp.float64)):
    i=wp.tid()
    vap=sat
    old=wp.float64(20e-6)
    seed0=old
    n=wp.float64(0.);peak=wp.float64(1.);dt=durations[i]/wp.float64(steps)
    massfac=wp.float64(1000.*4.*3.141592653589793/3.*917.)
    for j in range(steps):
        vap+=sat*(end-wp.float64(1.))/wp.float64(steps)
        s=vap/sat; peak=wp.max(peak,s)
        pos=wp.clamp((s-wp.float64(1.))/(end-wp.float64(1.))*wp.float64(fx.shape[1]-1),
                     wp.float64(0.),wp.float64(fx.shape[1]-1))
        k=wp.min(int(pos),fx.shape[1]-2)
        f=fx[which[i],k]+(pos-wp.float64(k))*(fx[which[i],k+1]-fx[which[i],k])
        pool=susceptible[i]
        dn=(pool-n)*(wp.float64(1.)-wp.exp(dt/dtau*wp.log(wp.float64(1.)-f/pool)))
        weight[i,j]=wp.float64(100.)*dn
        n+=dn
        rad[i,j]=dry
        loss=wp.float64(0.)
        for m in range(j+1):
            if weight[i,m]>wp.float64(0.):
                r=rad[i,m];t=r+ell
                new=wp.max(dry,wp.sqrt(t*t+wp.float64(2.)*g*dt*(s-wp.float64(1.)))-ell)
                loss+=weight[i,m]*(new-r)*(new*new+new*r+r*r)
                rad[i,m]=new
        t=old+ell
        radius=wp.sqrt(t*t+wp.float64(2.)*g*dt*(s-wp.float64(1.)))-ell
        loss+=num_seeds[i]*(radius-old)*(radius*radius+radius*old+old*old)
        old=radius
        vap-=loss*massfac
    total=wp.float64(0.)
    for j in range(steps):
        r=rad[i,j]
        total+=weight[i,j]*(r-dry)*(r*r+r*dry+dry*dry)
    oldmass=num_seeds[i]*(old-seed0)*(old*old+old*seed0+seed0*seed0)
    result[i,0]=n*wp.float64(100.)
    result[i,1]=peak
    result[i,2]=total*massfac
    result[i,3]=(total+oldmass)*massfac+vap-end*sat
    result[i,4]=vap/sat

def residence(out):
    d=load(); plateau=[]
    for name in ['dried','compact']:
        f=smooth(d[name],END)
        for pool,duration in product([.12,.3,1.],[10.,60.,600.,3600.]):
            active=-pool*np.expm1(duration/10*np.log1p(-f/pool))
            if duration==10:assert np.isclose(active,f)
            plateau.append(dict(model=name,susceptible=pool,seconds=duration,
                fixed_threshold_per_L=100*f,hazard_per_L=100*active))
    save_csv(out/'plateau.csv',plateau)
    wp.init();dev=wp.get_device('cuda:0');assert dev.is_cuda
    outrows=[];times=[]
    settings=list(product(['dried','compact'],[0.,.001]))
    cond=list(product(range(len(settings)),[.12,.3,1.],[0.,10.,100.],[600.,3600.]))
    model,pool,ns,dur=map(np.array,zip(*cond))
    radius=source_radii()
    for steps in [256,512,1024,2048]:
        start=time.perf_counter()
        x=np.linspace(1.,END,steps+1); curves=[]
        for name,cut in settings:
            v=d[name]
            curve=np.where(x>=v[0,0],smooth(v,x),0.)
            curves.append(np.where(curve>=cut,curve,0.))
        arr=lambda v:wp.array(np.asarray(v),dtype=wp.float64,device=dev)
        shape=(len(cond),steps)
        ans=wp.zeros((len(cond),5),dtype=wp.float64,device=dev)
        wp.launch(kinetic,len(cond),inputs=[arr(curves),wp.array(model,dtype=int,device=dev),
            arr(ns),arr(dur),arr(pool),10.,END,SAT,G,4*G*RHO/(VTH*SAT),radius,steps,
            wp.zeros(shape,dtype=wp.float64,device=dev),wp.zeros(shape,dtype=wp.float64,device=dev),ans],device=dev)
        wp.synchronize_device(dev);y=ans.numpy()
        assert np.isfinite(y).all() and np.max(abs(y[:,3]))<1e-10*SAT and np.min(y[:,4])>=1-1e-8
        assert np.all(y[:,0]>=0) and np.all(y[:,0]<=100*pool+1e-9)
        for (idx,p,ns0,seconds),(count,peak,ice,err,s) in zip(cond,y):
            name,cut=settings[idx]
            outrows.append(dict(model=name,cutoff=cut,susceptible=p,inherited_per_L=ns0,
                seconds=seconds,steps=steps,new_per_L=count,peak_Sice=peak,new_ice_mg_m3=ice*1e6,
                water_error_kg_m3=err,final_Sice=s))
        times.append(time.perf_counter()-start)
    save_csv(out/'residence.csv',outrows)
    info=dict(runs=len(outrows),times=times,device=dev.name,max_water_error=max(abs(r['water_error_kg_m3']) for r in outrows))
    (out/'residence-run.json').write_text(json.dumps(info,indent=2));print(info)
if __name__=='__main__':
    ap=ArgumentParser();ap.add_argument('output',type=Path);residence(ap.parse_args().output)

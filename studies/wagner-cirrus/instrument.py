# %% Test a physical scan bias in the cylindrical diffusion chamber.
import argparse
from itertools import product
import json
from scipy.optimize import root,brentq
from analysis import *

RADIUS=(.0791+.1018)/4
GAP=.01065
PRESSURE=99560.
def esi(t):return np.exp(9.550426-5723.265/t+3.53068*np.log(t)-.00728332*t)

def lamina(cold,warm,gap,flow):
    """Schiebel eqs. 3.13–3.15. Coordinate −1 cold to +1 warm."""
    t=(cold+warm)/2
    mu=1.716e-5*(t/273.15)**1.5*(273.15+111)/(t+111)
    rho=PRESSURE/(287.05*t)
    gamma=rho*9.80665*(gap/2)**2/(12*mu*t)
    ave=flow/60000/(2*np.pi*RADIUS*gap)
    conv=(warm-cold)*gamma
    # Integrate velocity from cold wall. Centerline is 50% of net flow.
    def median(z):
        return 1.5*ave*(z-z**3/3+2/3)+conv*(z*z-1)**2/4-ave
    z=brentq(median,-1,1)
    h=(z+1)/2;tlam=cold+(warm-cold)*h
    vapor=(1-h)*esi(cold)+h*esi(warm)
    return tlam,vapor/esi(tlam),bool(conv>=1.5*ave)

def infer(s,flow):
    guess=np.sqrt(2*np.log(s))/.115
    def residual(walls):
        t,v,_=lamina(*walls,GAP,flow)
        return t-228,(v-s)*10
    sol=root(residual,[228-guess,228+guess],tol=1e-10)
    assert np.max(np.abs(residual(sol.x)))<1e-7
    return sol.x

def run(out):
    data=load(); nominal=[]; fits=[]; grid=[]
    # Instrument pressure is a scenario. Nominal wall settings and separate
    # offsets for the reference and coated experiments are reconstructed.
    central_rows={state:v.copy() for state,v in data.items() if state in ['bare','dried']}
    for flow in [10.,12.5]:
        maps={}
        for key,v in central_rows.items():
            w=np.array([infer(x,flow) for x in v[:,0]])
            for x,(c,h) in zip(v[:,0],w):
                t,s,back=lamina(c,h,GAP,flow)
                nominal.append(dict(state=key,flow_L_min=flow,Sice=x,cold_K=c,warm_K=h,
                                    predicted_S=s,predicted_T=t,reverse_flow=back))
            maps[key]=[]
            for dc,dw,dgap in product([-.5,0,.5],[-.5,0,.5],[-.0008,0,.0008]):
                results=[lamina(c+dc,h+dw,GAP+dgap,flow) for c,h in w]
                t,s,back=map(np.array,zip(*results))
                assert np.all(np.diff(s)>0)
                maps[key].append(s)
                grid.append(dict(state=key,flow=flow,cold_bias=dc,warm_bias=dw,gap_bias_m=dgap,
                    Smin=float(np.min(s-v[:,0])),Smax=float(np.max(s-v[:,0])),
                    Tmin=t.min(),Tmax=t.max(),backflow_points=int(back.sum()),
                    rows_outside_published_S=int(np.sum((s<v[:,2]-1e-8)|(s>v[:,1]+1e-8)))))
        for ib,sb in enumerate(maps['bare']):
            for jf,sf in enumerate(maps['dried']):
                # Intersect the physical scenarios with the original reported error
                # intervals. Coverage flags, rather than clipping, identify invalid cases.
                b=central_rows['bare'];f=central_rows['dried']
                valid=np.all((sb>=b[:,2]-1e-8)&(sb<=b[:,1]+1e-8)) and np.all((sf>=f[:,2]-1e-8)&(sf<=f[:,1]+1e-8))
                vals=np.where(sb[None,:]<=sf[:,None],b[:,3]-b[:,4],0).max(axis=1)
                take=(f[:,3]>=.001)&(f[:,0]<=1.20)&(vals>0)
                qtop=float(np.min((f[take,3]+f[take,4])/vals[take]))
                changed={k:v.copy() for k,v in data.items()}
                changed['bare'][:,:3]=sb[:,None];changed['dried'][:,:3]=sf[:,None]
                bare=changed['bare'];bare[bare[:,3]<.001,3:]=.00065
                # The strong lower bound is evaluated on author's conservative
                # intervals. Do the full calculation for any weak ceiling that clears it.
                q=fit(changed,'random',cutoff=.001) if qtop>=.06675 or not valid else None
                fits.append(dict(flow=flow,bare_case=ib,dried_case=jf,within_error_rows=bool(valid),
                                 weak_q_ceiling=qtop,full_q=q))
    save_csv(out/'instrument-walls.csv',nominal);save_csv(out/'instrument-grid.csv',grid)
    save_csv(out/'instrument-order.csv',fits)
    t1=lamina(237.7,253.5,.0099,12.5)[0];t2=lamina(237.7,253.5,.0114,12.5)[0]
    report=dict(ref_wider_minus_narrower_K=t2-t1,published_magnitude_K=.78,
        pressure_Pa=PRESSURE,nominal_gap_m=GAP,mean_radius_m=RADIUS)
    (out/'instrument-benchmark.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);run(ap.parse_args().output)

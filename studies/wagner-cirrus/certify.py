# %% Cover all pairs of continuous scan calibrations with relaxed LP boxes.
import argparse
from analysis import *

def displaced(v,z):
    return v[:,0]+abs(z)*(v[:,1 if z>=0 else 2]-v[:,0])

def intervals(data,cell,jitter):
    res={k:v.copy() for k,v in data.items()}
    for state,interval in zip(['bare','dried'],[cell[:2],cell[2:]]):
        v=res[state]
        hi=displaced(v,min(1,interval[1]+jitter))
        lo=displaced(v,max(-1,interval[0]-jitter))
        v[:,1]=hi;v[:,2]=lo
        if state=='bare':
            low=v[:,3]<.001
            v[low,3:]=.00065
    return res

def cover(data,jitter):
    todo=[(-1.,1.,-1.,1.,0)]; rejected=[]; unresolved=[]
    while todo:
        a,b,c,d,depth=todo.pop()
        cell=(a,b,c,d);kw=dict(cutoff=.001)
        q=fit(intervals(data,cell,jitter),'random',**kw)
        if q is None:
            rejected.append(cell);continue
        x=(a+b)/2;y=(c+d)/2
        for zb,zf in [(x,y),(a,c),(a,d),(b,c),(b,d)]:
            small=intervals(data,(zb,zb,zf,zf),jitter)
            feasible=fit(small,'random',**kw)
            if feasible is not None:
                return dict(jitter=jitter,outcome='witness',cells_rejected=len(rejected),unresolved=len(unresolved),
                            covered_area_fraction=None,bare=zb,dried=zf,witness_q=feasible)
        if depth==12:
            unresolved.append(cell);continue
        for bl,br in [(a,x),(x,b)]:
            for fl,fr in [(c,y),(y,d)]:
                todo.append((bl,br,fl,fr,depth+1))
    cover=sum((b-a)*(d-c) for a,b,c,d in rejected)/4
    if not unresolved:assert np.isclose(cover,1)
    return dict(jitter=jitter,outcome='unresolved' if unresolved else 'excluded',cells_rejected=len(rejected),
                unresolved=len(unresolved),covered_area_fraction=cover,bare=None,dried=None,witness_q=None)

def run(out):
    d=load();save_csv(out/'calibration-cover.csv',[cover(d,h) for h in [0,.05,.1,.2,.3,.4,.5,.6,.75,1.]])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);run(ap.parse_args().output)

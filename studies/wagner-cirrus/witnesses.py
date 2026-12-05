# %% Independently verify constructive solutions in original measurement units.
import argparse
from analysis import *
from certify import intervals

def left_x(x,y,value):
    i=np.searchsorted(y,value-2e-10)
    if i==0:return x[0]
    if i==len(x):return x[-1]+1
    if y[i-1]>=value-2e-10:return x[i-1]
    return min(x[i],x[i-1]+(x[i]-x[i-1])*(value-y[i-1])/(y[i]-y[i-1]))

def verify(out):
    d=load()
    v=intervals(d,(.75,.75,-.75,-.75),.20)
    path=out/'witness-jitter.csv'
    q=fit(v,'random',cutoff=.001,save=path)
    x,b,p,fd,a=np.loadtxt(path,delimiter=',',skiprows=1).T
    assert np.max(abs(fd-(q*b+(1-q)*p)))<1e-9
    rows=[]
    for state,y in [('bare',b),('pristine',p),('dried',fd)]:
        # Allow roundoff from the solver but evaluate each point against its own errors.
        assert np.min(np.diff(y))>=-1e-8
        y=np.maximum.accumulate(y)
        last=-np.inf
        for j,(s,h,l,obs,err) in enumerate(v[state]):
            if state=='dried' and obs<.001:continue
            yl=0 if state=='pristine' else max(0,obs-err)
            yh=min(1,obs+err)
            lo=max(l,last,left_x(x,y,yl))
            # The lowest feasible humidity is also the one that leaves the most room
            # for every subsequent observation in an ordered scan.
            pred=np.interp(lo,x,y)
            assert lo<=h+1e-8 and yl-2e-8<=pred<=yh+2e-8,(state,j,lo,h,pred,yl,yh)
            rows.append(dict(state=state,row=j,nominal_Sice=s,witness_Sice=lo,
                             low_Sice=l,high_Sice=h,low_fraction=yl,high_fraction=yh,witness_fraction=pred))
            last=lo
    save_csv(out/'ordered-witness.csv',rows)
    for name in ['witness-selective-0.csv','witness-random-0.001.csv']:
        x,b,p,f,a=np.loadtxt(out/name,delimiter=',',skiprows=1).T
        assert np.all(np.diff(x)>0)
        for y in [b,p,f,a,b-a]:
            assert np.min(y)>-1e-8 and np.min(np.diff(y))>-1e-8
        for state,y in [('bare',b),('pristine',p),('dried',f)]:
            for s,hi,lo,obs,err in d[state]:
                if name.startswith('witness-random') and state=='dried' and obs<.001:continue
                assert np.interp(lo,x,y)<=obs+err+1e-8
                if state!='pristine':assert np.interp(hi,x,y)>=obs-err-1e-8
    return len(rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path)
    print(verify(ap.parse_args().output),'ordered witness observations')

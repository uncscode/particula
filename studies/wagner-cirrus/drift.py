# %% Smooth within-scan drift and a feasible random-exposure realization.
import argparse
from itertools import product
from scipy.stats import qmc
from analysis import *
from certify import displaced

def drift_rows(data,params):
    rows={s:v.copy() for s,v in data.items()}
    for state,(first,last) in zip(['bare','dried'],np.array(params).reshape(2,2)):
        v=rows[state];x=v[:,0].copy()
        z=first+(last-first)*(x-x[0])/(x[-1]-x[0])
        actual=x+np.abs(z)*np.where(z>=0,v[:,1]-x,v[:,2]-x)
        assert np.all(np.diff(actual)>0)
        v[:,:3]=actual[:,None]
        if state=='bare':
            v[v[:,3]<.001,3:]=.00065
    return rows

def run(out):
    data=load()
    trials=list(product([-1.,0.,1.],repeat=4))+list(2*qmc.Sobol(4,scramble=True,seed=7249).random_base2(10)-1)
    found=[];allrows=[]
    for param in trials:
        v=drift_rows(data,param)
        q=fit(v,'random',cutoff=.001)
        record=dict(bare_low=param[0],bare_high=param[1],dried_low=param[2],dried_high=param[3],min_q=q)
        allrows.append(record)
        if q is not None:found.append(record)
    save_csv(out/'smooth-drift.csv',allrows)
    if found:
        chosen=min(found,key=lambda row:max(abs(row['bare_high']-row['bare_low']),abs(row['dried_high']-row['dried_low'])))
        param=[chosen[k] for k in ['bare_low','bare_high','dried_low','dried_high']]
        v=drift_rows(data,param)
        fit(v,'random',cutoff=.001,save=out/'witness-smooth-drift.csv')
        (out/'drift-witness.json').write_text(json.dumps(dict(**chosen,feasible=len(found),trials=len(trials)),indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);run(ap.parse_args().output)

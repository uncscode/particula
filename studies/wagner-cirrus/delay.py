# %% Paired threshold displacement and exposure treatments.
import argparse
from analysis import *

def study(out):
    data=load();bare=data['bare'];d=data['dried']
    cases=[]
    for cut in [0,.001]:
        for delta in np.round(np.arange(0,.211,.0025),5):
            opts=dict(cutoff=cut,delay=delta)
            q=fit(data,'random',**opts)
            cases.append(dict(cutoff=cut,delay_Sice=delta,min_q=q,
                              max_q=fit(data,'random',objective='max_q',**opts) if q is not None else None,
                              full_exposure_fits=fit(data,'random',fixed_q=1,**opts) is not None))
    save_csv(out/'delay.csv',cases)
    # Central holdout: only calibrate and score paired rows within measured bare domain.
    # Fix the split before fitting. Use a COMMON set of rows for all candidate shifts.
    # Central interpolation of the pristine spectrum starts at its first reported value.
    # Fit only above the pristine measurement lower limit.
    band=(.095,.12)
    use=(d[:,0]>=max(bare[0,0]+band[1],data['pristine'][0,0])) & (d[:,0]<=bare[-1,0]+band[0])
    v=d[use]; train=np.arange(len(v))%2==0
    P=smooth(data['pristine'],v[:,0]); y=v[:,3]
    par=[]
    for delta in np.linspace(*band,251):
        B=smooth(bare,v[:,0]-delta)
        z=(B-P)[train]; q=np.clip(np.dot(z,(y-P)[train])/np.dot(z,z),0,1)
        pred=q*B+(1-q)*P
        par.append((np.mean((pred[train]-y[train])**2),q,delta,pred))
    mse,q,delta,pred=min(par,key=lambda x:x[0])
    # Zero-shift baseline allows the most favorable bare continuation for each held
    # out point separately, using the previously frozen weak fit.
    q0=json.loads((out/'bounds.json').read_text())['central_fit_q']
    hi=q0*np.where(v[:,0]<=bare[-1,0],smooth(bare,v[:,0]),1)+(1-q0)*P
    save_csv(out/'delay-holdout.csv',[dict(Sice=x[0],observed=x[3],observed_error=x[4],
        fold='train' if t else 'holdout',delayed=yhat,zero_delay_weak_upper=z)
        for x,t,yhat,z in zip(v,train,pred,hi)])
    (out/'delay-central.json').write_text(json.dumps(dict(n_train=int(sum(train)),n_holdout=int(sum(~train)),
        min_Sice=v[0,0],max_Sice=v[-1,0],shift=delta,q=q,shift_search=band,
        heldout_MAE_per_100=100*np.mean(np.abs(pred[~train]-y[~train])),
        max_heldout_error_per_100=100*np.max(np.abs(pred[~train]-y[~train]))),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);study(p.parse_args().output)

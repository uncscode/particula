# %% Challenge random exposure near onset, in the unmeasured bare tail,
# and challenge re-compaction with number loss and an independent mixture fit.
import argparse
from analysis import *

def challenges(out):
    d=load(); b=d['bare']; f=d['dried']; p=d['pristine']; r=d['compact']
    bounds=json.loads((out/'bounds.json').read_text())
    frac=fit(d,'random',cutoff=.001,objective='max_q')
    strong=f[-1,3]-f[-1,4]; pmax=np.min((p[:,3]+p[:,4])[p[:,2]>=f[-1,1]])
    bmin=(strong-(1-frac)*pmax)/frac
    checks=dict(min_strong_bare=bmin,max_last_bare=b[-1,3]+b[-1,4],
                min_secant=(bmin-b[-1,3]-b[-1,4])/(f[-1,1]-b[-1,2]),
                last_central_secant=(b[-1,3]-b[-3,3])/(b[-1,0]-b[-3,0]))
    shape=[]
    for start in [1.11,1.14,1.16,1.19,1.23]:
        for slope in [None,1.5,2,2.5,3,4,6,10]:
            shape.append(dict(start_Sice=start,tail_shape='concave' if slope is None else 'slope cap',
                max_slope=slope,min_q=fit(d,'random',cutoff=.001,tail_start=start,slope_limit=slope),
                max_q=fit(d,'random',cutoff=.001,tail_start=start,slope_limit=slope,objective='max_q')))
    save_csv(out/'bare-tail.csv',shape)
    drifts=[]
    for delta in [0.,.03,.05,.055,.06,.065,.07]:
        terms=[(x[3]+x[4])/(v[3]-v[4])
               for x in f[f[:,3]>=.001] for v in b[b[:,0]+delta<=x[0]]]
        drifts.append(dict(max_adverse_differential_Sice=delta,max_q=min(terms)))
    save_csv(out/'registration.csv',drifts)
    keep={'bare':f,'pristine':p,'dried':r}
    ret=[]
    for rule in ['upper','floor']:
        for cutoff in [0,.001]:
            kw=dict(pristine_rule=rule,cutoff=cutoff)
            ret.append(dict(pristine=rule,compact_cutoff=cutoff,
                min_survive=fit(keep,'random',**kw),
                max_survive=fit(keep,'random',objective='max_q',**kw)))
    save_csv(out/'survival-model.csv',ret)
    diam,dens=np.loadtxt(PACKET/'size.csv',delimiter=',',skiprows=1).T
    weights=dens*np.gradient(np.log10(diam))
    loss=bounds['selective_loss_min']; size=[]
    for split in [140,160,180,200]:
        use=diam>split; w=weights[use]/weights[use].sum();dd=diam[use]
        c=np.cumsum(w)-w/2
        size.append(dict(mode_split_nm=split,large_fraction=weights[use].sum()/weights.sum(),
            median_nm=np.interp(.5,c,dd),perfect_selection_cut_nm=np.interp(1-loss,c,dd)))
    save_csv(out/'size-assignment.csv',size)
    # Extreme-loss accounting for arbitrary overlap between ice and lost populations.
    lost=[]
    for select in [1.,.75,.5,.25,.1,strong]:
        needed=(strong-bounds['compact_max'])/(select-bounds['compact_max'])
        lost.append(dict(active_among_lost=select,required_lost_fraction=needed,
                         possible_with_survivors=bool(needed<1-1e-9)))
    save_csv(out/'loss.csv',lost)
    (out/'tail-required.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path)
    challenges(ap.parse_args().output)

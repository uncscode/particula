# %% Coherent instrument calibration, translational threshold, and raw-count checks.
import argparse
from itertools import product
from analysis import *

def calibrated_rows(data,shift):
    res={k:v.copy() for k,v in data.items()}
    b=res['bare']
    quiet=b[:,3]<.001
    b[quiet,3]=.00065
    b[quiet,4]=.00065
    for state,v in res.items():
        z=shift.get(state,0.)
        s=v[:,0]+abs(z)*(v[:,1 if z>0 else 2]-v[:,0])
        assert np.all(np.diff(s)>0)
        v[:,:3]=s[:,None]
    return res

def evaluate(out):
    d=load();rows=[]; scan=[]
    # Envelope for pristine and compact can be treated independently; the critical
    # differential calibration is between the bare reference run and the coated run.
    for zb,zf in product(np.linspace(-1,1,17),repeat=2):
        data=calibrated_rows(d,dict(bare=zb,dried=zf,pristine=zf,compact=zf))
        for cutoff in [0,.001]:
            for mode in ['random','selective']:
                q=fit(data,mode,cutoff=cutoff)
                rows.append(dict(bare=zb,coated=zf,cutoff=cutoff,model=mode,min_q=q,
                     max_q=fit(data,mode,cutoff=cutoff,objective='max_q') if q is not None else None))
    save_csv(out/'coherent.csv',rows)
    # Add just enough shift to probe physically distinct candidates under common calibration.
    for z,delta in product([-1,0,1],np.round(np.arange(0,.176,.005),4)):
        data=calibrated_rows(d,dict.fromkeys(d,z))
        q=fit(data,'random',delay=delta)
        scan.append(dict(calibration=z,delay=delta,min_q=q,
            max_q=fit(data,'random',delay=delta,objective='max_q') if q is not None else None,
            all_shifted=fit(data,'random',delay=delta,fixed_q=1) is not None))
    save_csv(out/'coherent-delay.csv',scan)
    pairs=[]
    for state,v in d.items():
        for x in v:
            for y in v:
                gap=(x[3]-x[4])-(y[3]+y[4])
                if x[1]<y[2] and gap>0:
                    pairs.append(dict(state=state,early_S=x[0],late_S=y[0],gap=gap))
    save_csv(out/'raw-conflicts.csv',pairs)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path)
    evaluate(ap.parse_args().output)

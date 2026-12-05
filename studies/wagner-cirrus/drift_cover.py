# %% Certify the continuous four-parameter affine scan-bias family.
import argparse
from analysis import *
from drift import drift_rows

def run(out):
    d=load()
    todo=[(np.full(4,-1.),np.ones(4),0)]; excluded=[];pending=[]; witness=None
    while todo:
        lo,hi,depth=todo.pop()
        # A true humidity is pointwise monotone in the chosen fractions of its
        # reported error. Its extrema therefore occur at opposite cell corners.
        lv=drift_rows(d,lo);hv=drift_rows(d,hi)
        vv={k:v.copy() for k,v in lv.items()}
        for k in ['dried','bare']:
            vv[k][:,1]=hv[k][:,0]
        if fit(vv,'random',cutoff=.001) is None:
            excluded.append(np.prod(hi-lo)/16);continue
        mid=(hi+lo)/2
        true=drift_rows(d,mid)
        q=fit(true,'random',cutoff=.001)
        if q is not None:
            witness=dict(parameters=mid.tolist(),min_q=q);break
        if depth==32 or len(excluded)>50000:
            pending.append(np.prod(hi-lo)/16);continue
        axis=depth%4
        hi_left=hi.copy();hi_left[axis]=mid[axis]
        lo_right=lo.copy();lo_right[axis]=mid[axis]
        todo.extend([(lo,hi_left,depth+1),(lo_right,hi,depth+1)])
    report=dict(witness=witness,cells_excluded=len(excluded),excluded_fraction=sum(excluded),
                pending_cells=len(pending),pending_fraction=sum(pending),remaining_cells=len(todo))
    if not pending and not witness:assert np.isclose(sum(excluded),1)
    (out/'affine-cover.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);run(ap.parse_args().output)

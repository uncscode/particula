"""A prospective test on the retained FT5 warm-parcel ensembles."""
# %%
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import binom
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
PACKET = HERE.parent
PARCEL = PACKET / 'parcel'
HISTORIES = ('low', 'middle', 'high')
STRESSES = ('nominal', '5% size', '10% size', '10% size + window mixing')
BLOCK_COUNTS = (1, 2, 4, 8, 16, 32, 64, 128)
REPEATS = 40000
SEED = 810064

def load_sources():
    gas = pd.read_csv(PARCEL/'inverse/gas-members.csv')
    members = gas[(gas.gate=='joint temperature accuracy') & (gas.added_engine_ppmv==0)]
    samples = {h: [] for h in HISTORIES}
    for bank, part in members.groupby('bank'):
        with np.load(PARCEL/'physics'/f'{bank}.npz') as raw:
            sizes = raw['ice_diameter_um']
            numbers = raw['ice_count_per_kg']
            for r in part.itertuples():
                use = numbers[r.template_id] > 0
                mass_weighted_number = numbers[r.template_id,use] * r.source_fraction
                samples[r.witness].append((np.log(sizes[r.template_id,use]), mass_weighted_number))
    return samples

def detector_response():
    obs = pd.read_csv(PACKET/'spectra/bins.csv').query('color=="orange"')
    channel = obs.loc[obs.number_fraction.idxmax()]
    edges = np.log([channel.lower_um,2.,channel.upper_um])
    sources = load_sources()
    probs = {}
    summary = []
    for history, parcels in sources.items():
        for scale in np.round(np.linspace(.9,1.1,21),2):
            for scatter in (.04,.06,.08):
                branch = []
                for diam, count in parcels:
                    cdf = ndtr((edges[:,None] - diam - np.log(scale))/scatter)
                    small, large = np.diff(cdf,axis=0) @ count
                    if small+large>0:
                        branch.append((small+large,large/(small+large)))
                total, q = np.array(branch).T
                weights = total/total.sum()
                p = weights@q
                probs[history,scale,scatter] = weights,q
                summary.append((history,scale,scatter,p,total.sum()))
    frame = pd.DataFrame(summary,columns=['history','size_gain','log_sd','split_probability','broad_count_per_equivkg'])
    expected = pd.read_csv(PARCEL/'inverse/gas-witnesses.csv').query(
        'gate=="joint temperature accuracy" and added_engine_ppmv==0').set_index('witness')
    for r in frame.query('size_gain==1 and log_sd==.04').itertuples():
        np.testing.assert_allclose(r.split_probability,expected.loc[r.history,'fraction_at_least_2_in_broad'],atol=1e-9)
    return probs,frame

def settings(stress):
    if stress=='nominal':
        return [(1.,.04,0.,0.)]
    width = .05 if stress=='5% size' else .10
    mixtures = [(0.,0.)]
    if stress==STRESSES[-1]:
        mixtures += [(.2,0.),(.2,.5),(.2,1.)]
    return [(gain,sd,mix,background) for gain in np.round(np.arange(1-width,1+width+.002,.01),2)
            for sd in (.04,.06,.08) for mix,background in mixtures]

def one_block(probs, history, setting, per_block):
    gain,sd,mix,background = setting
    w,q = probs[history,gain,sd]
    success = (1-mix)*q+mix*background
    if per_block==1:
        p=w@success
        return np.array([1-p,p])
    return binom.pmf(np.arange(per_block+1)[None,:],per_block,success[:,None]).T @ w

def normalize(dist):
    positive=np.maximum(0,dist)
    return positive/positive.sum()

def exact_design(probs, stress, per_block):
    variants=settings(stress)
    pmfs={h:np.array([one_block(probs,h,s,per_block) for s in variants]) for h in HISTORIES}
    rows=[]; rules=[]; heldout=[]
    for block_count in BLOCK_COUNTS:
        if block_count>1:
            for h in HISTORIES:
                pmfs[h]=np.array([normalize(fftconvolve(p,p)) for p in pmfs[h]])
        n=block_count*per_block
        k=np.arange(n+1)
        compatible=[]
        for h in HISTORIES:
            cdf=np.cumsum(pmfs[h],axis=1)
            low=np.argmax(cdf>=.025,axis=1).min()
            high=np.argmax(cdf>=.975,axis=1).max()
            rules.append((stress,per_block,block_count,n,h,low,high))
            compatible.append((k>=low)&(k<=high))
        compat=np.array(compatible); unique=compat.sum(axis=0)==1
        decision=np.where(unique,np.argmax(compat,axis=0),3)
        for i,h in enumerate(HISTORIES):
            correct=pmfs[h][:,decision==i].sum(axis=1)
            wrong=pmfs[h][:,(decision!=i)&(decision!=3)].sum(axis=1)
            worst=int(np.argmin(correct))
            rows.append((stress,per_block,block_count,n,h,correct.min(),wrong.max(),
                         *variants[worst]))
            heldout.append((block_count,i,h,decision,variants[worst],variants[int(np.argmax(wrong))]))
    return rows,rules,heldout

def validate(probs, table, all_designs):
    # Exact discrete reference distributions set the bands. Independent MC
    # generates clustered observations from a sampled parcel, not from those bands.
    rng=np.random.default_rng(SEED)
    out=[]
    for (stress,b),spec in all_designs.items():
        test=table[(table.stress==stress)&(table.pulses_per_block==b)]
        good=test.groupby('blocks').agg({'min_correct':'min','max_wrong':'max'})
        passed=good[(good.min_correct>=.80)&(good.max_wrong<=.05)]
        use=passed.index[0] if len(passed) else max(BLOCK_COUNTS)
        for blocks,i,h,decision,worst,wrong in spec:
            if blocks!=use:continue
            for reason,setting in [('least correct',worst),('most wrong',wrong)]:
                gain,sd,mix,bg=setting
                w,q=probs[h,gain,sd]
                correct_p=(1-mix)*q+mix*bg
                if b==1:
                    counts=rng.binomial(blocks,w@correct_p,REPEATS)
                else:
                    counts=np.empty(REPEATS,dtype=int)
                    for j in range(0,REPEATS,1000):
                        ids=rng.choice(len(w),size=(min(1000,REPEATS-j),blocks),p=w)
                        counts[j:j+len(ids)]=rng.binomial(b,correct_p[ids]).sum(axis=1)
                tally=np.bincount(decision[counts],minlength=4)
                out.append((stress,b,blocks,h,reason,gain,sd,mix,bg,REPEATS,*tally))
    return pd.DataFrame(out,columns=['stress','pulses_per_block','blocks','true_history','evaluation',
        'size_gain','log_sd','off_target','off_target_split','trials','low','middle','high','unresolved'])

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    probs,response=detector_response()
    response.to_csv(out/'response.csv',index=False,float_format='%.11g')
    data=[];limits=[];designs={}
    for stress in STRESSES:
        for b in (1,10):
            r,l,s=exact_design(probs,stress,b)
            data.extend(r);limits.extend(l);designs[stress,b]=s
    table=pd.DataFrame(data,columns=['stress','pulses_per_block','blocks','pulses','history','min_correct',
        'max_wrong','worst_size_gain','worst_log_sd','worst_off_target','worst_off_target_split'])
    pd.DataFrame(limits,columns=['stress','pulses_per_block','blocks','pulses','history',
        'accept_low','accept_high']).to_csv(out/'decision-bands.csv',index=False)
    table.to_csv(out/'design-power.csv',index=False,float_format='%.10g')
    validation=validate(probs,table,designs)
    validation.to_csv(out/'validation.csv',index=False)
    print(table.groupby(['stress','pulses_per_block','pulses']).min_correct.min().unstack().round(3).to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=HERE)
    main(parser.parse_args().output)

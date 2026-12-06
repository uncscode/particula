"""Compare one and two fixed optical thresholds on the same synthetic pulses."""
# %%
from pathlib import Path
import argparse
from itertools import product
import numpy as np
import pandas as pd
from scipy.special import ndtr, comb
from scipy.signal import fftconvolve
from detector import HERE, PACKET, HISTORIES, load_sources, normalize

def population_tables(ng, ns):
    scales=np.linspace(.90,1.10,ng)
    spreads=np.linspace(.04,.08,ns)
    obs=pd.read_csv(PACKET/'spectra/bins.csv').query('color=="orange"')
    ch=obs.loc[obs.number_fraction.idxmax()]
    edges=np.log([ch.lower_um,1.5,2.,ch.upper_um])
    tables={}
    for h,parts in load_sources().items():
        for gain,sd in product(scales,spreads):
            mass=[]
            for logd,n in parts:
                cdf=ndtr((edges[:,None]-np.log(gain)-logd)/sd)
                mass.append(np.diff(cdf,axis=0)@n)
            mass=np.array(mass)
            total=mass.sum(axis=1); take=total>0
            tables[h,gain,sd]=total[take]/total.sum(),mass[take]/total[take,None]
    return tables

def blocks(tables,b):
    out={}
    # A is number >= 1.5 and B subset >= 2; k=(b-A,A-B,B).
    A,B=np.array([(a,big) for a in range(b+1) for big in range(a+1)]).T
    for key,(w,p) in tables.items():
        joint=comb(b,A)*comb(A,B)*(w@(
            p[:,0,None]**(b-A)*p[:,1,None]**(A-B)*p[:,2,None]**B))
        out[key]=normalize(joint)
    return A,B,out

def bands(marginal,nblocks,alpha):
    pm=marginal
    for _ in range(int(np.log2(nblocks))):
        pm=normalize(fftconvolve(pm,pm))
    return np.searchsorted(np.cumsum(pm),[alpha/2,1-alpha/2])

def rule(tables,b,nblocks):
    A,B,probs=tables
    n=b*nblocks
    single=np.zeros(n+1,dtype=np.uint8)
    double=np.zeros((n+1,n+1),dtype=np.uint8)
    # Index one- and two-threshold decisions by counts above 1.5 and 2.
    for (history,_,_),joint in probs.items():
        marg2=np.bincount(B,weights=joint,minlength=b+1)
        l,r=bands(marg2,nblocks,.05)
        i=HISTORIES.index(history)
        single[l:r+1] |= 1<<i
        al,ar=bands(np.bincount(A,weights=joint,minlength=b+1),nblocks,.025)
        bl,br=bands(marg2,nblocks,.025)
        double[al:ar+1,bl:br+1] |= 1<<i
    lookup=np.array([3,0,1,3,2,3,3,3],dtype=np.uint8)
    return lookup[single],lookup[double]

def evaluate(data,decision,b,nblocks,reps,rng,phase):
    A,B,probs=data
    # Pack the two subset counts into integers for fast block convolution
    # by random sampling. Every trial shares one gain and response width.
    width=b*nblocks+1
    code=A*width+B
    rows=[]
    for key,p in probs.items():
        h,g,s=key;i=HISTORIES.index(h)
        # Each block count is an independent draw from the analytically
        # integrated parcel-level multinomial. Aggregate its outcome frequencies.
        nonzero=p>0
        freq=rng.multinomial(nblocks,normalize(p[nonzero]),size=reps)
        sums=freq@code[nonzero]
        p15,p2=np.divmod(sums,width)
        for label,answers in [('2 only',decision[0][p2]),('1.5 and 2',decision[1][p15,p2])]:
            counts=np.bincount(answers,minlength=4)
            rows.append((phase,label,b,nblocks,h,g,s,reps,counts[i],counts[:3].sum()-counts[i],counts[3]))
    return rows

COLS=['phase','rule','pulses_per_block','blocks','true_history','size_gain','log_sd','replicates','correct','wrong','unresolved']

def main(out):
    out.mkdir(exist_ok=True,parents=True)
    training=population_tables(21,3)
    validation=population_tables(41,5)
    trial_rng=np.random.default_rng(810065);val_rng=np.random.default_rng(810066)
    rows=[]
    for b in (1,10):
        train=blocks(training,b)
        for nblocks in (4,8,16,32,64,128,256,512):
            decide=rule(train,b,nblocks)
            this=evaluate(train,decide,b,nblocks,2000,trial_rng,'design')
            rows.extend(this)
            score=pd.DataFrame(this,columns=COLS).query('rule=="1.5 and 2"')
            if ((score.correct>=.81*score.replicates)&(score.wrong<=.045*score.replicates)).all() or nblocks==512:
                rows.extend(evaluate(blocks(validation,b),decide,b,nblocks,8000,val_rng,'validation'))
                break
    detail=pd.DataFrame(rows,columns=COLS)
    detail.to_csv(out/'two-threshold-trials.csv',index=False,float_format='%.5g')
    for name in ['correct','wrong']:
        detail[name+'_rate']=detail[name]/detail.replicates
    tab=detail.groupby(['phase','rule','pulses_per_block','blocks']).agg(
        min_correct=('correct_rate','min'),max_wrong=('wrong_rate','max'),trials=('replicates','sum')).reset_index()
    tab.to_csv(out/'two-threshold-summary.csv',index=False,float_format='%.7g')
    print(tab.query('phase=="validation"').to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=HERE)
    main(parser.parse_args().output)

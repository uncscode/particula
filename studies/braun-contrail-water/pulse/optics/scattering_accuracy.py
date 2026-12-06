"""Check interpolation against direct Mie calculations on the actual fitted ice cohorts."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scattering import HERE,ANNULI,INDICES,integrate

def main(output):
    packet=HERE.parent.parent
    member=pd.read_csv(packet/'parcel/inverse/gas-members.csv')
    member=member[(member.gate=='joint temperature accuracy') & (member.added_engine_ppmv==0)]
    table=pd.read_csv(output/'angular-response.csv')
    thresholds=pd.read_csv(output/'thresholds.csv')
    frames=[]
    for b,g in member.groupby('bank',sort=False):
        with np.load(packet/'parcel/physics'/f'{b}.npz') as bank:
            for row in g.itertuples():
                m=bank['ice_count_per_kg'][row.template_id]*row.source_fraction
                d=bank['ice_diameter_um'][row.template_id]
                idx=m>0
                frames.append(pd.DataFrame(dict(witness=row.witness,weight=m[idx],diameter=d[idx])))
    cohorts=pd.concat(frames,ignore_index=True)
    unique,inverse=np.unique(cohorts.diameter,return_inverse=True)
    exact=integrate(unique,INDICES['ice'],ANNULI.values(),96)
    result=[]
    for j,mode in enumerate(ANNULI):
        key='ice_'+mode+'_um2'
        tab=np.interp(unique,table.diameter_um,table[key])
        for witness,g in cohorts.groupby('witness',sort=False):
            ii=inverse[g.index]
            w=g.weight.to_numpy()
            rel=abs(tab[ii]/exact[ii,j]-1)
            for material in INDICES:
                label=material if mode=='collected' else material+'_wide'
                th=thresholds[thresholds.calibration==label].signal_um2.to_numpy()
                observed=np.searchsorted(th,exact[ii,j],side='right')
                interpolated=np.searchsorted(th,tab[ii],side='right')
                result.append(dict(witness=witness,calibration=label,cohorts=len(w),
                        max_relative_signal_error=rel.max(),count_weighted_mean_error=np.average(rel,weights=w),
                        fraction_changing_assigned_channel=w[observed!=interpolated].sum()/w.sum()))
    res=pd.DataFrame(result)
    res.to_csv(output/'scattering-cohort-checks.csv',index=False,float_format='%.12g')
    print('Unique sizes',len(unique),'extremes',min(unique),max(unique))
    print(res.to_string(index=False))
    src=pd.read_csv(packet/'spectra/bins.csv').query('color=="orange"')
    broad=src.loc[src.number_fraction.idxmax()]
    folds=[]
    for medium in INDICES:
        for m in ANNULI:
            for calib in INDICES:
                label=calib if m=='collected' else calib+'_wide'
                a=table[(table.diameter_um>=broad.lower_um)&(table.diameter_um<=broad.upper_um)]
                tx=thresholds[(thresholds.calibration==label)&(thresholds.edge_um==2.)].signal_um2.iloc[0]
                sig=a[medium+'_'+m+'_um2'].to_numpy();d=a.diameter_um.to_numpy()
                ix=np.flatnonzero((sig[1:]>=tx)!=(sig[:-1]>=tx))
                for i in ix:
                    x=d[i]+(tx-sig[i])*(d[i+1]-d[i])/(sig[i+1]-sig[i])
                    folds.append(dict(particle=medium,calibration=label,trigger_diameter_um=x,
                                      crossing='up' if sig[i+1]>sig[i] else 'down'))
    pd.DataFrame(folds).to_csv(output/'scattering-threshold-crossings.csv',index=False,float_format='%.12g')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=HERE)
    main(p.parse_args().output)

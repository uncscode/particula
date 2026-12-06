"""Partition the frozen water that shares a pulse split among native channels."""
import numpy as np
import pandas as pd
from refit import HERE,get_bank,EDGES,BROAD,load_response,forward,save

def main():
    table=pd.read_csv(HERE/'refit-native-profile-members.csv')
    grid,sig,e,thresholds=load_response("water")
    inside=(e[:-1]>=EDGES[BROAD]-1e-7)&(e[1:]<=EDGES[BROAD+1]+1e-7)
    bank={tag:get_bank(tag) for tag in table.bank.unique()}
    rows=[]
    for (anchor,extremum),group in table.groupby(['anchor','extremum'],sort=False):
        total=np.zeros(8)
        for tag,g in group.groupby('bank'):
            meta,data=bank[tag];ix=meta.set_index('template_id').loc[g.template_id].index
            byid=pd.Index(meta.template_id);ii=byid.get_indexer(ix);assert np.all(ii>=0)
            d=data['ice_diameter_um'][ii];n=data['ice_count_per_kg'][ii]
            dry=data['dry_diameter_um'][ii]
            ice=n*np.maximum(d**3-dry**3,0)*917*np.pi/6*1e-18
            direct=forward(d,n,grid,sig,thresholds)
            count_ge=forward(d,np.where(d>=2,n,0),grid,sig,thresholds)
            projected=forward(d,ice,grid,sig,thresholds)
            w=g.source_fraction.to_numpy()
            total+=w@np.column_stack([ice.sum(1),projected[:,0],projected[:,1:-1][:,inside].sum(1),
                                    direct[:,1:-1][:,inside].sum(1), count_ge[:,1:-1][:,inside].sum(1),
                                    (ice*(d<2)).sum(1),(ice*((d>=2)&(d<3))).sum(1),(ice*(d>=3)).sum(1)])
        mass,under,broad,num,large,small,mid,big=total
        assert abs(small+mid+big-mass)<1e-6
        rows.append(dict(anchor=anchor,extremum=extremum,mass=mass,underflow_ice_kg_kg=under,
                     broad_channel_ice_kg_kg=broad,other_detected_ice_kg_kg=mass-under-broad,
                     physically_ge2_fraction_in_broad=large/num,ice_kg_kg_D_lt2=small,
                     ice_kg_kg_D_2to3=mid,ice_kg_kg_D_ge3=big))
    save('native-mass-partition',rows)
if __name__=='__main__':
    main()

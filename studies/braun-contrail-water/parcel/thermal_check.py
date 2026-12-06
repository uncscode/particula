"""Temperature and outlet uncertainty challenges for the warm-origin solver."""
# %%
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'physics'))
from run import build, run

cases=[]
for family in ['sparse','dense','coarse']:
    for tex,rhw in [(313.15,.60),(321,.365),(328.15,.30)]:
        for T in np.arange(229,234.01,.1):
            row=build('orange',family)
            row.update(ambient_K=T,ambient_rhi=1.,early_rhi=1.,outlet_K=tex,outlet_RHw=rhw,
                       age_s=1.,distance_m=100.)
            cases.append(row)
thermal,_,stats=run(pd.DataFrame(cases),64,2048,'cpu')
cols=['family','outlet_K','outlet_RHw','ambient_K','ice_detected_count_per_kg','d32_um','ice_kg']
thermal[cols].to_csv(HERE/'thermal-sweep.csv',index=False,float_format='%.10g')
print(stats)
comparisons=[]
for keys,g in thermal.groupby(cols[:3]):
    nums=np.interp([229.5,230.3,230.7,231.5],g.ambient_K,g.ice_detected_count_per_kg)
    comparisons.append(dict(family=keys[0],outlet_K=keys[1],RHw=keys[2],
        ratio_at_229p5_vs_231p5=nums[0]/nums[3],ratio_at_230p3_vs_230p7=nums[1]/nums[2]))
pd.DataFrame(comparisons).to_csv(HERE/'thermal-contrast.csv',index=False,float_format='%.9g')
print(pd.DataFrame(comparisons))
# Only conditions with substantial suspension in all three passages enter
# comparisons of ratios to flight. Test the magnitude as well as sign.
rows=[]
for fuel in ['sparse','dense','coarse']:
    for tex,rhw in [(320.,.34),(321.,.365),(322.,.39)]:
        for rh_off in [-3,0,3,6,9]:
            for sp in ['orange','green','blue']:
                for t_off in np.arange(-1.,1.001,.25):
                    row=build(sp,fuel,rh_off,1,1,1,t_off)
                    row.update(outlet_K=tex,outlet_RHw=rhw)
                    rows.append(row)
data,_,time_stats=run(pd.DataFrame(rows),64,2048,'cpu')
print(time_stats)
data[['spectrum','rh_offset_pct','temp_offset_K']+cols].to_csv(HERE/'passage-thermal.csv',index=False,float_format='%.10g')
obs=dict(orange=2.5e15,blue=4.6e14,green=1.8e14)
ratios=[]
for (family,tex,rh),g in data.groupby(['family','outlet_K','rh_offset_pct']):
    for shared in [True,False]:
        choices=[g[g.spectrum==sp].reset_index(drop=True) for sp in obs]
        for i,o in choices[0].iterrows():
            if not .75*obs['orange']<=o.ice_detected_count_per_kg<=1.25*obs['orange']:continue
            c=[]
            for group,sp in zip(choices[1:],('blue','green')):
                vals=group.iloc[[i]] if shared else group
                ix=np.argmin(abs(np.log((vals.ice_detected_count_per_kg.to_numpy()+1)/obs[sp])))
                c.append(vals.iloc[ix])
            b,e=c
            ratios.append(dict(family=family,outlet_K=tex,rh_offset_pct=rh,shared_temperature_shift=shared,
                orange_T_shift=o.temp_offset_K,blue_T_shift=b.temp_offset_K,green_T_shift=e.temp_offset_K,
                orange_count=o.ice_detected_count_per_kg,blue_count=b.ice_detected_count_per_kg,
                green_count=e.ice_detected_count_per_kg,blue_factor=b.ice_detected_count_per_kg/obs['blue'],
                green_factor=e.ice_detected_count_per_kg/obs['green'],
                max_fold_error=max(max(x,1/x) if x>0 else np.inf for x in (
                    o.ice_detected_count_per_kg/obs['orange'],b.ice_detected_count_per_kg/obs['blue'],
                    e.ice_detected_count_per_kg/obs['green']))))
r=pd.DataFrame(ratios)
r.to_csv(HERE/'passage-thermal-comparison.csv',index=False,float_format='%.9g')
if len(r): print(r.sort_values('max_fold_error').groupby('shared_temperature_shift').head(1).to_string(index=False))

"""Replot three warm-origin ensembles conditioned on the orange spectrum and tracer."""
# %%
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
p=Path(__file__).resolve().parent
base=p/'inverse'
obs=pd.read_csv(p.parent/'spectra/bins.csv').query('color=="orange"')
selected='gate=="joint temperature accuracy" and added_engine_ppmv==0'
w=pd.read_csv(base/'gas-witnesses.csv').query(selected).set_index('witness')
m=pd.read_csv(base/'gas-members.csv').query(selected)
palette={'low':'#137b80','middle':'#906300','high':'#985389'}
# Optical count scatter uses the same log-diameter normal distribution as inverse/response.py.
a,b=obs.iloc[6][['lower_um','upper_um']]
x=np.unique(np.r_[np.linspace(a,b,161),2.,a,b])
rows=[];gas_rows=[];vals={}
for group,frame in m.groupby('bank'):
    with np.load(p/'physics'/(group+'.npz')) as loaded:
        keeprows=frame.template_id.astype(int).unique()
        counts=loaded['ice_count_per_kg'][keeprows]
        diam=loaded['ice_diameter_um'][keeprows]
        data=pd.read_csv(p/'physics'/(group+'.csv')).iloc[keeprows]
        for j,k in enumerate(keeprows):
            vals[group,k]=counts[j],diam[j],data.iloc[j]
cases=list(palette)
for case in cases:
    grid=np.zeros(len(x))
    for member in m[m.witness==case].itertuples():
        n,d,r=vals[member.bank,member.template_id]
        occ=(n>0)&(d>0)
        logd=np.log(d[occ])
        grid+=member.source_fraction*((ndtr((np.log(x)[:,None]-logd)/.04)-
                    ndtr((np.log(a)-logd)/.04))@n[occ])
    grid/=grid[-1]
    expect=w.loc[case,'fraction_at_least_2_in_broad']
    assert abs(1-np.interp(2,x,grid)-expect)<1e-6
    rows+=list(zip([case]*len(x),x,grid))
    mom=w.loc[case]
    # Common dissolved/entrained reservoir excluded: this is emulator-induced
    # vapor enhancement relative to its own upstream air; the carrier engine is then added.
    state=m[m.witness==case]
    liquid=sum(r.source_fraction*vals[r.bank,r.template_id][2].liquid_kg for r in state.itertuples())
    source=vals[state.iloc[0].bank,int(state.iloc[0].template_id)][2]
    bgT=230.43315
    bgwater=.9458513*np.exp(9.550426-5723.265/bgT+3.53068*np.log(bgT)-.00728332*bgT)/40000
    extra=(8.938-mom.total_physical_ice_kg_kg-liquid)/.01801528
    extra-=bgwater*(40000*source.outlet_volume_m3/(8.314462618*source.outlet_K))
    ppm=1e-3*5.92119*extra/(source.release_N2O_kg/.0440128)
    gas_rows.append(dict(case=case,emulator_vapor_ppm=ppm,combined_vapor_low_ppm=ppm+.9*4.12203,
            combined_vapor_high_ppm=ppm+1.1*4.12203,measured_vapor_ppm=4.44353))
curves=pd.DataFrame(rows,columns=['case','optical_size_um','within_channel_cumulative_fraction'])
curves.to_csv(p/'three-scenario-sizes.csv',index=False,float_format='%.10g')
pd.DataFrame(gas_rows).to_csv(p/'three-scenario-vapor.csv',index=False,float_format='%.9g')

# %%
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'semibold'})
fig,(left,right)=plt.subplots(1,2,figsize=(11.5,4.7),width_ratios=[1.25,1],layout='constrained')
for case in cases:
    d=curves[curves.case==case]
    color=palette[case]
    left.plot(d.optical_size_um,d.within_channel_cumulative_fraction,color=color,linewidth=2.2,label=case.capitalize()+' mass')
    left.scatter(2,1-w.loc[case,'fraction_at_least_2_in_broad'],s=34,color=color,zorder=4)
left.axvline(2,color='.25',linestyle=':',lw=1)
left.set(xlim=(a,b),ylim=(-.035,1.04),xlabel='Optical diameter (µm)',ylabel='Fraction of channel count at or below diameter',title='Inside the 1.10–2.83 µm channel')
left.yaxis.set_major_formatter(PercentFormatter(1));left.legend(fontsize=9,loc='lower right',frameon=False)
for y,case in enumerate(cases[::-1]):
    mass=w.loc[case,'total_physical_ice_kg_kg']
    right.barh(y,mass,height=.42,color=palette[case])
    right.text(mass+.45,y,f'{mass:.2f}',va='center')
right.set_yticks([0,1,2],labels=['High mass','Middle mass','Low mass'])
right.axvline(8.938,c='black',ls='--',lw=1.2)
right.text(8.938,2.47,'8.938 kg emitted',ha='center',fontsize=9)
right.set(xlim=(0,27),ylim=(-.55,2.78),xlabel='Total kg of ice per equivalent kg H₂',title='Water frozen in the modeled plume')
fig.suptitle('Three histories with the same apparent ice count, effective diameter and tracer',fontsize=15,fontweight='semibold')
fig.savefig(p/'three-scenarios.png',dpi=175)

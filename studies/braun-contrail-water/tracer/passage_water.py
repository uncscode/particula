# %% Apply the supplement shapes to passages independently reconstructed from Figure 7.
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
SPECTRA=ROOT.parent/'spectra'
bounds=pd.read_csv(SPECTRA/'bounds.csv')
bins=pd.read_csv(SPECTRA/'bins.csv')
source=pd.read_csv(ROOT/'source-scenarios.csv')
use=(bounds.intervals_per_bin==128)&(bounds.effective_tolerance_um=='0.05')
rows=[]
for name,group in bins.groupby('color'):
    observed=group.iloc[0].aei_per_kg
    entries=bounds[use & bounds.color.eq(name)]
    y=group.dropna(subset=['y_plateau'])
    # The centers in micrometers and counts are read from bins.csv. The
    # normalized number weights are constant across each drawn log-density step.
    centers=(y.lower_um*y.upper_um)**.5
    weights=y.density_per_log10_cm3*np.log10(y.upper_um/y.lower_um)
    center_m3=np.average(centers**3,weights=weights)
    per_ice=917*np.pi/6*1e-18
    models=[('geometric bin centers','central',center_m3*per_ice*observed)]
    models += [(r.scenario,r.bound,r.mass_kg_kg) for r in entries.itertuples()]
    for scenario, edge, specmass in models:
        # M/AEI is the per-crystal mass; the published number index cancels.
        mass_one=specmass/observed
        d30=(mass_one/per_ice)**(1/3)
        for s in source[source.spectrum==name].itertuples():
            proportion=(d30/s.closure_diameter_um)**3
            rows.append(dict(spectrum=name,shape=scenario,bound=edge,d30_um=d30,
                mixing_slope_pa_per_K=s.mixing_slope_pa_per_K,
                exhaust_K=s.exhaust_K,source_n2o_ppm=s.source_n2o_ppm,
                reference_volume=s.reference_volume,ice_per_emitted_vapor=proportion,
                ice_minus_emitted_vapor_ppm=(proportion-1)*s.water_vapor_available_ppm))
out=pd.DataFrame(rows)
out.to_csv(ROOT/'passage-water.csv',index=False,float_format='%.8g')
print(out[out['shape'].isin(['ink','geometric bin centers'])].groupby(['spectrum','shape','reference_volume'])[['ice_per_emitted_vapor','ice_minus_emitted_vapor_ppm']].agg(['min','max']).round(2))
# %% Couple each actual timing/stroke alternative to its own water supply.
timing=pd.read_csv(ROOT/'timing-sensitivity.csv')
whole=timing[timing.window.eq('passage')]
nominal=pd.read_csv(ROOT/'matched-windows.csv').query('window=="passage"').set_index('spectrum')
extreme_rows=[]
for (name,ref,shape),m in out.groupby(['spectrum','reference_volume','shape']):
    dilute=whole[whole.spectrum.eq(name)]
    n0,ice0=nominal.loc[name,['n2o_ppb','ice_cm3']]
    den=dilute.n2o_ppb.to_numpy()/n0
    ice=dilute.ice_cm3.to_numpy()/ice0
    ratio=m.ice_per_emitted_vapor.to_numpy()[:,None]*(ice/den)
    # Convert each source state back to equivalent gas mixing ratio using the
    # corresponding molar ratio, avoiding cancellation errors near closure.
    source_here=source[source.spectrum.eq(name)&source.reference_volume.eq(ref)]
    keys=['mixing_slope_pa_per_K','exhaust_K','source_n2o_ppm']
    complete=m.merge(source_here[keys+['water_vapor_available_ppm']],on=keys,validate='many_to_one',sort=False)
    water=complete.water_vapor_available_ppm.to_numpy()[:,None]*den
    delta=(ratio-1)*water
    extreme_rows.append(dict(spectrum=name,reference_volume=ref,shape=shape,
                        min_ice_to_source=ratio.min(),max_ice_to_source=ratio.max(),
                        min_ice_minus_available_ppm=delta.min(),max_ice_minus_available_ppm=delta.max()))
pd.DataFrame(extreme_rows).to_csv(ROOT/'passage-water-graphical-range.csv',index=False,float_format='%.7g')

# %% Reduce the saved layer spectra to paired effects and verify cloud moments.
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


def main():
    root = Path(__file__).resolve().parent
    out=root/'results'
    props=pd.read_csv(out/'properties.csv')
    flux=pd.read_csv(out/'layer.csv')
    selected=props[props.wave_um==.804]
    states=pd.read_csv(root.parent/'results/states.csv')
    states=states[states.bins==256]
    pairs=selected.merge(states,on=['case','coating','stage'],validate='one_to_one')
    assert len(selected)==len(pairs)==4*selected.case.nunique()
    np.testing.assert_allclose(pairs.ice_L,pairs.number_L,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(pairs.reff_um,pairs.r_eff_um,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(pairs.tau_area,2*pairs.area_path_m2_m2,rtol=1e-7,atol=1e-12)
    # Full optical equivalent spheres include the small solid core's volume.
    np.testing.assert_allclose(pairs.iwc_mg_m3,2*pairs.IWP_g_m2,rtol=1e-5,atol=1e-9)
    checked=['direct','diffuse','reflected','layer_absorbed','bottom_absorbed']
    full=flux.pivot(index=['case','stage','scenario','wave_um'],columns='coating',values=checked)
    delta=pd.DataFrame({c+'_delta_pp':100*(full[c].dried-full[c].compact) for c in checked})
    delta.to_csv(out/'paired.csv')
    subset=flux[flux.wave_um==.804].pivot(index=['case','stage','coating'],columns='scenario',values='reflected')
    change=abs(subset.exact804_32-subset.exact804_16)
    stats=dict(cases=int(selected.case.nunique()),reported_states=len(selected),
          input_sha256=hashlib.sha256((root.parent/'results/spectra.csv').read_bytes()).hexdigest(),
          exact_16_to_32_max_pp=100*change.max(),exact_16_to_32_max_relative=(change/subset.exact804_32).max(),
          max_parent_IWC_delta_mg_m3=float(abs(pairs.iwc_mg_m3-2*pairs.IWP_g_m2).max()))
    (out/'checks.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))

if __name__=='__main__':
    main()

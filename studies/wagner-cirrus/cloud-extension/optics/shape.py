# %% Can uncertain crystal habit reverse the paired reflection ordering?
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from radiation import MU0,WAVE_M,layer


def main():
    root=Path(__file__).resolve().parent/'results'
    table=pd.read_csv(root/'properties.csv')
    cases=['reference','mass_57','mass_59','sweep_38','fixed_mass','inherited']
    rows=[]
    for case in cases:
        for stage in ('peak','mixed'):
            group=table[(table.case==case)&(table.stage==stage)]
            def flux(coat,g):
                chosen=group[group.coating==coat].sort_values('wave_um')
                assert np.allclose(chosen.wave_um*1e-6,WAVE_M)
                optics=dict(tau=chosen.tau.to_numpy(),ssa=chosen.ssa.to_numpy(),
                            g=np.full(len(WAVE_M),g))
                return layer(optics,streams=16)['reflected'][1]
            def contrast(g):
                return 100*(flux('dried',g)-compact)
            compact=flux('compact',.77)
            low=contrast(.74); mid=contrast(.77); high=contrast(.80)
            crossover=brentq(contrast,.74,.80) if low*high<0 else np.nan
            rows.append(dict(case=case,stage=stage,compact_g=.77,
                       dried_g074_delta_pp=low,dried_g077_delta_pp=mid,
                       dried_g080_delta_pp=high,dried_g_for_equal_reflection=crossover))
    pd.DataFrame(rows).to_csv(root/'angular-sensitivity.csv',index=False)

if __name__=='__main__':
    main()

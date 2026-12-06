# %%
"""Area and mass checks independent of Mie extinction."""
import numpy as np
import pandas as pd
from study import OUT, FUEL_WATER, RHO, inventory, save

bins=pd.read_csv(OUT.parent/'spectra/bins.csv')
rows=[]
for color,g in bins.groupby('color'):
    n=g.aei_per_kg.iloc[0]
    de=g.effective_diameter_um.iloc[0]
    d=np.sqrt(g.lower_um*g.upper_um)
    mass=inventory(g.number_fraction*n,d)
    # M = (2/3) rho N <area> D32 for compact spheres; ED rounds to 0.1 µm.
    max_area=1.5*FUEL_WATER/(RHO*n*(de-.05)*1e-6)*1e12
    min_area_double=1.5*2*FUEL_WATER/(RHO*n*(de+.05)*1e-6)*1e12
    rows.append(dict(color=color,midpoint_mass_kg_per_kg=mass,
                     closure_density_at_midpoints_kg_m3=RHO*FUEL_WATER/mass,
                     closure_physical_size_scale=(FUEL_WATER/mass)**(1/3),
                     area_upper_closure_um2=max_area,area_lower_double_um2=min_area_double))
save('area.csv',rows)

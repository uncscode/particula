"""Forward spherical-particle scattering in the CAS acceptance, and scenario thresholds."""
# %%
from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import isotonic_regression
from scipy.special import roots_legendre
from particula.optics import (get_cross_sections, get_differential_cross_sections,
                             get_mie_coefficients, get_mie_efficiencies,
                             get_scattering_amplitudes)

HERE = Path(__file__).resolve().parent
WAVELENGTH = 658e-9
INDICES = {'ice': 1.31, 'water': 1.3314}
ANNULI = {'collected': (4.,12.), 'wide': (4.2,13.2)}

def quadrature(degrees, order):
    """Weights include full azimuth; Gauss nodes are in cos(theta)."""
    lower,upper = np.cos(np.deg2rad(degrees))[::-1]
    z,w=roots_legendre(order)
    mu=0.5*((upper-lower)*z+lower+upper)
    return np.arccos(mu),np.pi*(upper-lower)*w

def integrate(diameters,index,annuli,order):
    rules=[quadrature(r,order) for r in annuli]
    angle=np.concatenate([v[0] for v in rules])
    signals=np.empty((len(diameters),len(annuli)))
    for start in range(0,len(diameters),96):
        end=min(start+96,len(diameters))
        x=np.pi*diameters[start:end]*1e-6/WAVELENGTH
        coefficients=get_mie_coefficients(index,x)
        amp=get_scattering_amplitudes(coefficients,angle)
        ds=get_differential_cross_sections(amp.perpendicular,amp.parallel,WAVELENGTH).unpolarized*1e12
        for j,(_,weights) in enumerate(rules):
            signals[start:end,j]=ds[:,j*order:(j+1)*order]@weights
    return signals

def size_grid():
    # Even-number subinterval counts permit every-other-node validation.
    return np.r_[np.geomspace(.005,.1,401)[:-1],np.linspace(.1,10.1,5001)[:-1],
                 np.linspace(10.1,80.1,10001)]

def thresholds(d,s,edges,log_sd=.08):
    # A hypothetical calibration interpolating monotone *smoothed* pulse heights.
    # The raw Mie signal remains oscillatory and supplies every forward particle.
    log_grid=np.linspace(np.log(d[0]),np.log(d[-1]),16001)
    log_signal=np.interp(log_grid,np.log(d),np.log(s))
    smoothed=gaussian_filter1d(log_signal,log_sd/(log_grid[1]-log_grid[0]),mode='nearest',truncate=4.)
    monotone=isotonic_regression(smoothed).x
    values=np.exp(np.interp(np.log(edges),log_grid,monotone))
    return values

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    source=pd.read_csv(HERE.parent.parent/'spectra/bins.csv')
    edges=np.unique(np.r_[source.lower_um,source.upper_um,1.5,2.])
    d=size_grid()
    frame=pd.DataFrame({'diameter_um':d})
    thresh=[]
    checks=[]
    alternative=[]
    refinements=[]
    for material,index in INDICES.items():
        raw=integrate(d,index,ANNULI.values(),48)
        assert (np.isfinite(raw)&(raw>0)).all()
        angle_d=np.array([.01,.5,1.,1.5,2.,2.82630815871,5.,8.4,15.,30.,50.,75.])
        angle_coarse=integrate(angle_d,index,ANNULI.values(),24)
        angle_fine=integrate(angle_d,index,ANNULI.values(),96)
        angle_nom=integrate(angle_d,index,ANNULI.values(),48)
        total=integrate(angle_d,index,[(0.,180.)],512)[:,0]
        radius=angle_d*.5e-6
        analytic=get_cross_sections(get_mie_efficiencies(radius,WAVELENGTH,index),radius).scattering*1e12
        np.testing.assert_allclose(total,analytic,rtol=2e-8,atol=0)
        for k,diam in enumerate(angle_d):
            checks.append(dict(material=material,diameter_um=diam,full_sphere_um2=total[k],
                           efficiency_cross_section_um2=analytic[k],
                           relative_error=abs(total[k]/analytic[k]-1),
                           angle_24_vs_96=max(abs(angle_coarse[k]/angle_fine[k]-1)),
                           angle_48_vs_96=max(abs(angle_nom[k]/angle_fine[k]-1))))
        even,odd=np.arange(0,len(d),2),np.arange(1,len(d),2)
        for j,det in enumerate(ANNULI):
            name=material if det=='collected' else material+'_wide'
            frame[f'{material}_{det}_um2']=raw[:,j]
            values=thresholds(d,raw[:,j],edges)
            # A nondecreasing calibration may map two prospective diameter
            # edges to the same pulse height. Keep ties: a zero-width pulse
            # interval represents an unresolved physical-diameter split.
            assert np.all(np.diff(values)>=0), name
            for width in (.04,.08,.16,.24):
                test=thresholds(d,raw[:,j],edges,width)
                for edge,sig in zip(edges,test):
                    alternative.append(dict(calibration=name,log_diameter_sd=width,edge_um=edge,signal_um2=sig))
            for edge,v in zip(edges,values):
                thresh.append(dict(calibration=name,edge_um=edge,signal_um2=v))
            coarse=thresholds(d[even],raw[even,j],edges)
            interp=np.exp(np.interp(np.log(d[odd]),np.log(d[even]),np.log(raw[even,j])))
            central=(d[odd]>=.01)&(d[odd]<=8.40)
            relative=abs(interp/raw[odd,j]-1)
            refinements.append(dict(calibration=name,
                  max_edge_relative_shift=max(abs(coarse/values-1)),minimum_adjacent_ratio=min(values[1:]/values[:-1]),
                  colliding_pairs=int(np.sum(np.diff(values)==0)),
                  bank_median_interpolation_error=np.median(relative[central]),
                  bank_p99_interpolation_error=np.quantile(relative[central],.99),
                  bank_max_interpolation_error=max(relative[central]),
                  full_max_interpolation_error=max(relative),diameter_at_full_max_um=d[odd][np.argmax(relative)]))
    frame=frame[['diameter_um','ice_collected_um2','water_collected_um2','ice_wide_um2','water_wide_um2']]
    frame.to_csv(out/'angular-response.csv',index=False,float_format='%.13g')
    table=pd.DataFrame(thresh)
    table.to_csv(out/'thresholds.csv',index=False,float_format='%.13g')
    pd.DataFrame(checks).to_csv(out/'scattering-validation.csv',index=False,float_format='%.13g')
    pd.DataFrame(alternative).to_csv(out/'scattering-calibration-widths.csv',index=False,float_format='%.13g')
    pd.DataFrame(refinements).to_csv(out/'scattering-refinement.csv',index=False,float_format='%.13g')
    print(pd.DataFrame(refinements).to_string(index=False))
    print(table[table.edge_um.isin([1.5,2.])].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=HERE)
    args=p.parse_args()
    main(args.output)

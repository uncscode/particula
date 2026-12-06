"""CAS observation operator for physically evolved ice cohorts on one source basis."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT=Path(__file__).resolve().parent
BINS=pd.read_csv(ROOT.parent.parent/'spectra/bins.csv')
OBS={}
for c,frame in BINS.groupby('color',sort=False):
    OBS[c]={'index':frame.aei_per_kg.iloc[0], 'ED':frame.effective_diameter_um.iloc[0],
            'fraction':frame.number_fraction.to_numpy()}
edges_frame=BINS[BINS.color=='orange']
EDGES=np.r_[edges_frame.lower_um,edges_frame.upper_um.iloc[-1]]
BROAD=int(np.argmax(OBS['orange']['fraction']))
BROAD_LO=EDGES[BROAD]; BROAD_HI=EDGES[BROAD+1]
ICE=917*np.pi/6*1e-18  # kg per cubic micrometre diameter

def _numerator(log_median,log_lo,log_hi,sigma,k):
    """Truncated moments of a response lognormal in *optical* diameter."""
    if sigma>0:
        centered=log_median+k*sigma**2
        prob=ndtr((log_hi-centered)/sigma)-ndtr((log_lo-centered)/sigma)
        return np.exp(k*log_median+.5*(k*sigma)**2)*prob
    return np.exp(k*log_median)*((log_median>=log_lo)&(log_median<log_hi))

def observation(diameter,number,scale=1.,sigma=0.,chunk=256,dry_diameter=None,mass_per_particle=None):
    """Project one or many templates; results are additive per source kg.

    Columns: 20 detected number bins; optical moments M2,M3; physical M3,
    cumulative optical counts in the channel at ≥2 µm; full physical ice M3.
    Number and moments use units of 10^15 crystals and micrometres.
    """
    d=np.atleast_2d(np.asarray(diameter,dtype=float))
    n=np.atleast_2d(np.asarray(number,dtype=float))
    if d.shape!=n.shape or not np.isfinite(n).all() or np.any(n<0):
        raise ValueError('Cohorts require finite nonnegative weights and matching shapes')
    if not np.isfinite(d[n>0]).all() or np.any(d[n>0]<=0):
        raise ValueError('Each occupied ice cohort requires a positive finite diameter')
    dry=np.zeros_like(d) if dry_diameter is None else np.broadcast_to(dry_diameter,d.shape)
    active=n>0
    if not np.isfinite(dry[active]).all() or np.any(dry[active]<0) or np.any(dry[active]>d[active]+1e-6):
        raise ValueError('Immersed core exceeds the size of an occupied ice cohort')
    out=np.zeros((len(d),len(EDGES)-1+5))
    for j in range(0,len(d),chunk):
        dj=np.where(n[j:j+chunk]>0,d[j:j+chunk],1.)
        nj=n[j:j+chunk]/1e15
        dryj=np.where(nj>0,dry[j:j+chunk],0.)
        water_volume=np.maximum(0.,dj**3-dryj**3)
        if mass_per_particle is not None:
            water_volume=np.where(nj>0,mass_per_particle[j:j+chunk]/ICE,0.)
        x=np.log(dj*scale)
        hist=out[j:j+chunk,:-5]
        for i,(lo,hi) in enumerate(zip(EDGES[:-1],EDGES[1:])):
            hist[:,i]=(nj*_numerator(x,np.log(lo),np.log(hi),sigma,0)).sum(1)
        def moment(k):
            return _numerator(x,np.log(EDGES[0]),np.log(EDGES[-1]),sigma,k)
        out[j:j+chunk,-5]=(nj*moment(2)).sum(1)
        out[j:j+chunk,-4]=(nj*moment(3)).sum(1)
        out[j:j+chunk,-3]=(nj*water_volume*moment(0)).sum(1)
        out[j:j+chunk,-2]=(nj*_numerator(x,np.log(2.),np.log(BROAD_HI),sigma,0)).sum(1)
        out[j:j+chunk,-1]=(nj*water_volume).sum(1)
        if not np.allclose(hist.sum(1),(nj*moment(0)).sum(1),atol=1e-11,rtol=1e-10):
            raise ValueError('CAS channel counts failed conservation')
    return out

def metrics(vec,obs,ice_sampling=1.):
    counts=vec[:-5]; total=counts.sum()
    fraction=counts/max(total,1e-100)
    M2,M3,physical_M3,above,M3_all=vec[-5:]
    d32=M3/M2 if M2>0 else np.nan
    ae=total*ice_sampling*1e15
    return dict(predicted_index=ae,observed_index=obs['index'],count_error_fraction=ae/obs['index']-1,
        optical_M2_um2_per_kg=M2*ice_sampling*1e15,optical_M3_um3_per_kg=M3*ice_sampling*1e15,
        total_variation=np.abs(fraction-obs['fraction']).sum()/2 if total>0 else np.nan,observed_D32_um=obs['ED'],
        D32_um=d32,D32_error_um=d32-obs['ED'],fraction_at_least_2_in_broad=above/counts[BROAD] if counts[BROAD]>0 else np.nan,
        detected_physical_ice_kg_kg=physical_M3*1e15*ICE,apparent_physical_ice_kg_kg=ice_sampling*physical_M3*1e15*ICE,
        apparent_optical_ice_kg_kg=ice_sampling*M3*1e15*ICE,total_physical_ice_kg_kg=M3_all*1e15*ICE,
        broad_channel_fraction=fraction[BROAD],apparent_ice_factor=ice_sampling)

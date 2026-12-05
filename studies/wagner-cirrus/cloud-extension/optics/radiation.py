# %% Monochromatic ice-layer optics for the two coating histories.
"""Run with PYTHONPATH pointing to the Particula revision in the packet."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legvander
from particula.optics import (
    SolarInput, SpectralColumn, get_mie_coefficients, get_mie_efficiencies,
    get_scattering_amplitudes, lambertian_surface,
    solve_shortwave,
)

HERE = Path(__file__).resolve().parent
WAVE_UM = np.array([0.550, 0.804, 1.600, 2.200])
WAVE_M = WAVE_UM * 1e-6
DEPTH_M = 500.0
RHO_ICE = 917.0
MU0 = np.cos(np.deg2rad(45.0))
PHASE_ORDER = 64


def refractive_indices():
    wavelength, n, k = np.loadtxt(
        HERE / "index-knots.csv", delimiter=",", skiprows=1, unpack=True
    )
    return (np.interp(np.log(WAVE_UM), np.log(wavelength), n)
            + 1j * np.exp(np.interp(np.log(WAVE_UM), np.log(wavelength), np.log(k))))


def read_spectra(path):
    groups = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            key = row["case"],row["stage"],row["coating"]
            n, r = float(row["number_L"]), float(row["radius_um"])
            assert n >= 0 and r >= 0 and np.isfinite([n,r]).all()
            groups[key].append((r*1e-6, n*1e3))
    return groups


def exact_phase_804(radii, number, index):
    """Integrate angular scattering over the native truncated Mie series.

    A series of order N gives a differential scattering intensity polynomial
    of degree at most 2N in cos(theta). Degrees through 2N+64 include all the
    phase moments used here. A Gauss rule with N+33 nodes integrates this
    polynomial exactly in exact arithmetic.
    """
    wave = WAVE_M[1]
    coeff = get_mie_coefficients(index,2*np.pi*radii/wave)
    mu, weights = roots_legendre(coeff.electric.shape[-1]+PHASE_ORDER//2+1)
    amp = get_scattering_amplitudes(coeff,np.arccos(mu))
    # Cross section integrated over azimuth is 2 pi / k^2 times the
    # unpolarized squared amplitude, where k=2*pi/lambda in the ambient air.
    intensity = ((np.abs(amp.parallel)**2+np.abs(amp.perpendicular)**2)*0.5)
    weighted = (number @ intensity)*(wave**2/(2*np.pi))*DEPTH_M*weights
    return weighted @ legvander(mu,PHASE_ORDER)


def properties(rows):
    """Number-weighted physical cross sections, single scattering and moments."""
    spectral = np.zeros((4,len(WAVE_M)))
    iwp = area = number = 0.
    exact_sum = np.zeros(PHASE_ORDER+1)
    index = refractive_indices()
    # No radius binning. Chunk size limits allocation for coefficient vectors.
    for off in range(0,len(rows),32):
        r,n = np.asarray(rows[off:off+32]).T
        keep = (r>0)&(n>0)
        r,n = r[keep],n[keep]
        if not len(r):
            continue
        iwp += np.sum(4*np.pi/3*r**3*RHO_ICE*n)*DEPTH_M
        area += np.sum(np.pi*r*r*n)*DEPTH_M
        number += np.sum(n)
        weights = (np.pi*r*r*n*DEPTH_M)[:,None]
        m = get_mie_efficiencies(r[:,None], WAVE_M, index)
        exact_sum += exact_phase_804(r,n,index[1])
        for accum, coeff in zip(spectral, (
                m.extinction, m.scattering, m.absorption, m.scattering*m.asymmetry)):
            accum += np.sum(weights*coeff,axis=0)
    extinction,scattering,absorption,phase_first = spectral
    assert np.allclose(extinction,scattering+absorption,rtol=1e-12,atol=1e-14)
    albedo = np.divide(scattering,extinction,out=np.zeros_like(scattering),where=extinction>0)
    asymmetry = np.divide(phase_first,scattering,out=np.zeros_like(scattering),where=scattering>0)
    effective = 3*iwp/(4*RHO_ICE*area)*1e6 if area>0 else 0.
    assert np.isclose(exact_sum[0],scattering[1],rtol=1e-5,atol=1e-15)
    if scattering[1] > 0:
        exact_sum /= exact_sum[0]
        assert np.isclose(exact_sum[1],asymmetry[1],rtol=1e-5,atol=1e-10)
    else:
        exact_sum[0] = 1.
    return dict(exact=exact_sum,tau=extinction,ssa=np.clip(albedo,0.,1.),g=asymmetry,
                iwp=iwp,area=area,number=number/1e3,r_eff=effective)


def layer(props, streams=16, lower_albedo=0., phase="sphere_g", depth_scale=1.):
    tau = props["tau"]*depth_scale
    g = np.full(len(tau),.77) if phase=="field_g" else props["g"]
    phase_moments = g[:,None]**np.arange(PHASE_ORDER+1)
    if phase=="exact_804":
        phase_moments[1,:] = props["exact"]
    column = SpectralColumn(WAVE_M, np.array([DEPTH_M,0.]),tau[None,:],
                            props["ssa"][None,:],phase_moments[None,:,:])
    # Incident horizontal irradiance at each wavelength is one in the chosen
    # spectral units. Results therefore equal fractions of incident irradiance.
    sun = SolarInput(WAVE_M,MU0,np.ones(len(tau))/MU0,np.zeros(len(tau)))
    surface = lambertian_surface(WAVE_M,np.full(len(tau),lower_albedo))
    flux = solve_shortwave(column,sun,surface,streams=streams)
    direct,diffuse,up=flux.direct_down[-1],flux.diffuse_down[-1],flux.up[0]
    received = direct+diffuse
    absorbed = 1-up-(1-lower_albedo)*received
    assert np.allclose(direct,np.exp(-tau/MU0),rtol=1e-10,atol=1e-12)
    assert min(up.min(),diffuse.min(),absorbed.min())>=-1e-8
    return dict(reflected=up,direct=direct,diffuse=diffuse,
                layer_absorbed=absorbed,bottom_absorbed=(1-lower_albedo)*received)


def save(path, rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(path,out):
    out.mkdir(exist_ok=True,parents=True)
    raw=read_spectra(path)
    assert raw
    props={key:properties(rows) for key,rows in sorted(raw.items())}
    layers=[]; path_rows=[]
    for case in sorted({k[0] for k in raw}):
        for stage in ("peak","mixed"):
            for coat in ("dried","compact"):
                props.setdefault((case,stage,coat),properties([]))
    for (case,stage,coating),p in sorted(props.items()):
        key=dict(case=case,stage=stage,coating=coating)
        scenarios=[("base16",16,0.,"sphere_g",1.),("coarse8",8,0.,"sphere_g",1.),
                   ("fine32",32,0.,"sphere_g",1.),("field_g",16,0.,"field_g",1.),
                   ("bright",16,.6,"sphere_g",1.),
                   ("exact804_8",8,0.,"exact_804",1.),
                   ("exact804_16",16,0.,"exact_804",1.),
                   ("bright_exact804",32,.6,"exact_804",1.),
                   ("bright_field_g",16,.6,"field_g",1.),
                   ("exact804_32",32,0.,"exact_804",1.)]
        compact=props[case,stage,"compact"]
        if compact["iwp"]>0 and p["iwp"]>0:
            scenarios.append(("compact_mass",16,0.,"sphere_g",compact["iwp"]/p["iwp"]))
        for label,streams,surface,phase,scale in scenarios:
            meas=layer(p,streams,surface,phase,scale)
            for j,w in enumerate(WAVE_UM):
                if phase=="exact_804" and j!=1:
                    continue
                layers.append({**key,"scenario":label,"wave_um":w,"mass_scale":scale,
                    **{name:vals[j] for name,vals in meas.items()}})
        for j,w in enumerate(WAVE_UM):
            path_rows.append({**key,"wave_um":w,"number_L":p["number"],
                "IWP_g_m2":p["iwp"]*1e3,"r_eff_um":p["r_eff"],
                "area_path_m2_m2":p["area"],"tau":p["tau"][j],
                "mass_extinction_m2_kg":p["tau"][j]/p["iwp"] if p["iwp"] else "",
                "ssa":p["ssa"][j],"sphere_g":p["g"][j]})
    save(out/"layer.csv",layers)
    save(out/"properties.csv",path_rows)
    clear=properties([])
    flux=layer(clear)
    assert np.max(abs(flux["reflected"]))<1e-14 and np.min(flux["direct"])>=1-1e-14
    # Scattering-free control has closed-form direct and layer-absorbed flux.
    absorber={**clear,"tau":np.full(len(WAVE_M),.5)}
    flux=layer(absorber)
    assert np.allclose(flux["layer_absorbed"],1-np.exp(-.5/MU0),rtol=1e-9)
    assert np.max(abs(flux["diffuse"]))<1e-12


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--spectra",type=Path,default=HERE.parent/"results"/"spectra.csv")
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args=parser.parse_args()
    run(args.spectra,args.out)

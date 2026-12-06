"""Predict tracer-matched chase concentrations, and test a rare ambient ice class.

The gas balance uses equal sampled air volumes and neglects small dilution
differences from vapor removal. Differential ice sampling is explicit in the
apparent index. A positive vapor residual includes engine water. For the
large-crystal challenge we add a dilute, passive existing crystal AFTER early
activation and integrate its radius back to an earlier position.
"""
# %%
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

HERE=Path(__file__).resolve().parent
R=8.314462618
P=40000.
MW=.01801528
MT=.0440128
flight=pd.read_csv(HERE.parent/"tracer"/"matched-windows.csv")
flight=flight[flight.window=="passage"].set_index("spectrum")
fit=pd.read_csv(HERE/"inverse"/"final"/"fits.csv")
bank=pd.read_csv(HERE/"physics"/"bank.csv")
source=bank.iloc[0]
rows=[]
for r in fit[fit.calibration=="central"].itertuples():
    obs=flight.loc[r.spectrum]
    nt_mol=source.release_N2O_kg/MT
    tracer=obs.n2o_ppb*1.e-9
    # Subtract the ambient vapor displaced by the original outlet gas as a small
    # first-order mole excess correction. All bank members share outlet state.
    src_vap=8.938/MW
    src_moles=P*source.outlet_volume_m3/(R*source.outlet_K)
    eice=np.exp(9.550426-5723.265/obs.temp_K+3.53068*np.log(obs.temp_K)-.00728332*obs.temp_K)
    bg_h2o=obs.ambient_rhi_pct/100*eice/P
    plume_vap=tracer/nt_mol*(src_vap-(r.total_physical_ice_kg_kg+
                  r.template_mean_liquid_kg)/MW-bg_h2o*src_moles)*1.e6
    concentrations={}
    for v,vol in [('ambient',R*obs.temp_K/P),('standard',R*273.15/101325)]:
        concentrations[v]=r.predicted_index*tracer/nt_mol/vol*1.e-6
    rows.append(dict(spectrum=r.spectrum,family=r.family,response=r.response,
        ice_cm3_observed=obs.ice_cm3,ice_cm3_predicted_ambient=concentrations['ambient'],
        ice_cm3_predicted_standard=concentrations['standard'],
        tracer_ppb_observed=obs.n2o_ppb,outlet_tracer_kg_equivkg=source.release_N2O_kg,
        vapor_ppm_emulator=plume_vap,
        vapor_ppm_with_engine_low=plume_vap+.9*obs.co2_ppm,
        vapor_ppm_with_engine_high=plume_vap+1.1*obs.co2_ppm,
        vapor_ppm_observed=obs.water_ppm))
pd.DataFrame(rows).to_csv(HERE/"flight-checks.csv",index=False,float_format="%.8g")

# %%
bins=pd.read_csv(HERE.parent/"spectra"/"bins.csv")
target=bins[(bins.color=="orange") & (bins.lower_um>31)&(bins.lower_um<32)].iloc[0]
obs=flight.loc["orange"]
d_at_probe=np.sqrt(target.lower_um*target.upper_um)
duration=(obs.separation_m-58)/100
large_conc=obs.ice_cm3*target.number_fraction
records=[]
for temperature in [230.3, obs.temp_K]:
    for rh in [.85, obs.ambient_rhi_pct/100,1.05]:
        for alpha in [.3,1.]:
            # Maxwell spherical deposition, vapor diffusion and thermal
            # resistance, transition and Kelvin corrections, same units as
            # parcel solver. Constant environment after x=58 m. Dilute tracers.
            es=np.exp(9.550426-5723.265/temperature+3.53068*np.log(temperature)-.00728332*temperature)
            dv=2.11e-5*101325/P*(temperature/273.15)**1.94
            k=.024*temperature/273.15
            lv=2.83435e6+(1850.-2100.)*(temperature-273.15)
            coeff=1./(917*(461.52*temperature/(dv*es)+lv/(k*temperature)*(lv/(461.52*temperature)-1)))
            meanpath=3*dv/np.sqrt(8*461.52*temperature/np.pi)
            kelvin=2*.109/(917*461.52*temperature)
            def rate(t,y):
                rad=y[0]*1.e-6
                kn=meanpath/rad
                beta=(1+kn)/(1+(4/(3*alpha)+.377)*kn+4/(3*alpha)*kn*kn)
                return [1.e6*coeff*beta*(rh-np.exp(kelvin/rad))/rad]
            init=solve_ivp(rate,(duration,0),[d_at_probe/2],rtol=1e-11,atol=1e-11).y[0,-1]*2
            records.append(dict(T_K=temperature,RHi=rh,accommodation=alpha,seconds=duration,
                initial_diameter_um=init,terminal_diameter_um=d_at_probe,
                tail_cm3=large_conc,tail_per_litre=large_conc*1000,
                tail_ice_mg_m3=large_conc*1.e6*917*np.pi/6*(d_at_probe*1.e-6)**3*1.e6))
pd.DataFrame(records).to_csv(HERE/"rare-ice.csv",index=False,float_format="%.8g")
print(pd.DataFrame(rows).query('spectrum=="orange"').to_string(index=False))
print(pd.DataFrame(records).agg(["min","max"]))

# %% Feed the rare class through the same optical response. Compute a synthetic
# supplement fraction, accounting for leakage into the two adjacent channels.
from scipy.special import ndtr
from scipy.stats import binom
sigma=.04
tail_bin_probability=(ndtr(np.log(target.upper_um/d_at_probe)/sigma)-
                      ndtr(np.log(target.lower_um/d_at_probe)/sigma))
h=pd.read_csv(HERE/"inverse"/"final"/"histograms.csv")
cases=fit[(fit.spectrum=="orange")&(fit.calibration=="central")&(fit.match)]
mixtures=[]
for r in cases.itertuples():
    individual=h[(h.family==r.family)&(h.response==r.response)&
                 (h.calibration=="central")&(h.spectrum=="orange")]
    probability=individual.predicted_fraction.to_numpy()
    tail_pdf=np.diff(ndtr(np.log(np.r_[individual.lower_um,individual.upper_um.iloc[-1]]
                                    /d_at_probe)/sigma))
    frac=(target.number_fraction-probability[target.name%20])/(tail_bin_probability-probability[target.name%20])
    apparent_count=r.predicted_index*frac/(1-frac)
    d3=r.apparent_optical_ice_kg_kg/(917*np.pi/6*1.e-18)
    d2=d3/r.D32_um
    d32=(d3+apparent_count*d_at_probe**3*np.exp(4.5*sigma**2))/(
         d2+apparent_count*d_at_probe**2*np.exp(2*sigma**2))
    tv=np.sum(np.abs((1-frac)*probability+frac*tail_pdf-individual.observed_fraction))/2
    mixtures.append(dict(family=r.family,response=r.response,preexisting_fraction=frac,
        tail_bin_detection_probability=tail_bin_probability,concentration_per_litre_if_ambient=frac*obs.ice_cm3*1000,
        combined_D32_um=d32,combined_TV=tv,combined_apparent_AEI=r.predicted_index+apparent_count,
        tail_ice_apparent_kg_equivkg=apparent_count*917*np.pi/6*(d_at_probe*1.e-6)**3,
        base_physical_ice_kg_equivkg=r.detected_physical_ice_kg_kg,
        fraction_above_two_in_broad=r.fraction_at_least_2_in_broad))
mix=pd.DataFrame(mixtures)
mix.to_csv(HERE/"rare-ice-superposition.csv",index=False,float_format="%.8g")
# Design sensitivity only. One-sided exact binomial test for two fixed simple
# model predictions of an optical diameter above 2 um within the broad channel.
powers=[]
a=cases[cases.family=="coarse"].set_index("response").fraction_at_least_2_in_broad
for wrong_side in (0.,.05,.10):
    p0,p1=[v*(1-wrong_side)+(1-v)*wrong_side for v in (a['sampling ratio fit'],a['co-sampled'])]
    for n in range(1,5001):
        cutoff=int(binom.isf(.05,n,p0))+1
        size=binom.sf(cutoff-1,n,p0)
        power=binom.sf(cutoff-1,n,p1)
        if power>=.80:
            powers.append(dict(equal_error_probability=wrong_side,lower_p=p0,higher_p=p1,
                independent_detections=n,critical_count=cutoff,actual_type_I=size,power=power))
            break
pd.DataFrame(powers).to_csv(HERE/"subchannel-power.csv",index=False,float_format="%.8g")
print(mix.to_string(index=False))
print(pd.DataFrame(powers).to_string(index=False))

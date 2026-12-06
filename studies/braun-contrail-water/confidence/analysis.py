# %%
"""FT5 structural ambiguity and conditional, calibrated detection power."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, norm
from particula.experimental_design import calibrate_test
from particula.particles import create_particle_data_from_radii

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WATER = 8.938
RHO = 917.0
ALPHA = 0.05
TARGET = 0.80
CAMPAIGNS = 200_000


def save(name, rows):
    pd.DataFrame(rows).to_csv(HERE / name, index=False, float_format="%.12g")


def inventory(numbers, diameters):
    state = create_particle_data_from_radii(
        radii=np.asarray(diameters) * 0.5e-6,
        population=np.asarray(numbers), density=RHO, distribution_type="discrete",
    )
    return float(state.species_mass_inventory.sum())


def indistinguishable_spectra():
    observed = pd.read_csv(STUDY / "spectra/bins.csv")
    extremes = pd.read_csv(STUDY / "spectra/witness.csv")
    rows, spectra = [], []
    for label, orange_mass in [('all equal', 8.25), ('orange exhaust exactly', WATER),
                               ('orange twice exhaust', 2 * WATER)]:
        for color, bins in observed.groupby('color', sort=False):
            population = extremes[extremes.color == color].copy()
            target = orange_mass if color == 'orange' else 8.25
            ends = population.groupby('bound').mass_kg_kg.first()
            fraction = (target - ends.lower) / (ends.upper - ends.lower)
            assert 0 <= fraction <= 1
            population['weight'] = population.number_fraction * np.where(
                population.bound == 'upper', fraction, 1 - fraction)
            weights = population.weight.to_numpy()
            d = population.diameter_um.to_numpy()
            np.testing.assert_allclose(weights.sum(), 1., atol=1e-11)
            measured_bins = np.bincount(population.bin_index, weights=weights,
                                        minlength=len(bins))
            np.testing.assert_allclose(measured_bins, bins.number_fraction, atol=1e-10)
            d32 = np.dot(weights, d**3) / np.dot(weights, d**2)
            np.testing.assert_allclose(d32, bins.effective_diameter_um.iloc[0], atol=1e-8)
            mass = inventory(weights * bins.aei_per_kg.iloc[0], d)
            np.testing.assert_allclose(mass, target, atol=1e-8)
            rows.append(dict(explanation=label, spectrum=color, D32_um=d32,
                             ice_kg_per_equivalent_kg=mass,
                             max_bin_number_fraction_error=max(abs(measured_bins-bins.number_fraction))))
            for v in population.itertuples():
                spectra.append(dict(explanation=label, spectrum=color, bin=v.bin_index,
                                    diameter_um=v.diameter_um, number_fraction=v.weight))
    save('matched-summaries.csv', rows)
    save('matched-distributions.csv', spectra)


def calibrated(z, alternative_shift):
    # The statistic is expressed in standard errors. Shared calibration under
    # each contrast is included analytically before applying the decision.
    result = calibrate_test(z[0], z[1], z[2] + alternative_shift, alpha=ALPHA)
    return dict(threshold_z=result.threshold, false_positives=int(result.table[0, 1]),
                true_positives=int(result.table[1, 1]), experiments_per_arm=len(z[0]),
                false_positive_rate=result.false_positive_rate,
                empirical_power=result.power, mc_low=result.power_interval[0],
                mc_high=result.power_interval[1], fp_mc_low=result.false_positive_interval[0],
                fp_mc_high=result.false_positive_interval[1])


def gaussian_streams(seed):
    return [np.random.default_rng(s).standard_normal(CAMPAIGNS)
            for s in np.random.SeedSequence(seed).spawn(3)]


def photo_pair():
    n_low, n_high = 4.2e13, 3.8e15
    d_min, d_dry_max, d_humid_min = .5, 2.8, 4.
    # If the humid summary is D32 then E[D^3]=D32 E[D^2]>=D32*d_min^2.
    # If it is D30, E[D^3]=D30^3, a stronger minimum.
    lower_ice = inventory([n_high], [(d_humid_min*d_min**2)**(1/3)])
    upper_dry = inventory([n_low], [d_dry_max])
    ratio = lower_ice/upper_dry
    rows = []
    z = gaussian_streams(15592)
    for n_sd,d_sd in [(.10,.05),(.25,.10),(.50,.20)]:
        for bias in [1.,2.]:
            # Fixed detected population: optical sizes (including lower edge)
            # in each passage share its scale. Common multiplicative gains cancel.
            se = np.sqrt(2*(n_sd**2 + 9*d_sd**2))
            conservative_z = np.log(ratio/bias)/se
            lower95 = (ratio/bias)*np.exp(-norm.ppf(.95)*se)
            # Under equal true masses the true bound is <=1. Worst null bias
            # inflates by B. Least favorable bias for power suppresses by B.
            shift = np.log(ratio/bias**2)/se
            rows.append(dict(index_log_sd=n_sd, diameter_log_sd=d_sd,
                             ratio_bias_limit=bias, observed_ratio_bound=ratio,
                             humid_mass_lower=lower_ice, dry_mass_upper=upper_dry,
                             ratio_lower95=lower95, conservative_model_p=norm.sf(conservative_z),
                             analytic_worst_power=norm.sf(norm.ppf(.95)-shift),
                             **calibrated(z, shift)))
    save('figure11-sensitivity.csv',rows)


def vapor_power():
    z = gaussian_streams(74698)
    rows=[]
    for reading_sd, m, pairs, bias in [(50.,1,1,0.),(25.,1,1,0.),
                (50.,16,1,0.),(50.,224,1,0.),(50.,16,10,0.),(50.,16,10,.5),
                (1.,1,1,0.),(1.,1,4,.25)]:
        # A signal is an independent paired in-plume-minus-reference
        # drawdown, after source and engine correction, with proper sign.
        # m effective independent readings per *side*, not raw clock ticks.
        se=reading_sd*np.sqrt(2/(m*pairs))
        for delta in [1.,2.54]:
            shift=(delta-2*bias)/se
            rows.append(dict(sd_per_reading_ppmv=reading_sd,
                effective_readings_per_side=m,independent_pairs=pairs,
                differential_bias_bound_ppmv=bias, signal_ppmv=delta,
                standard_error_ppmv=se, analytic_power=norm.sf(norm.ppf(.95)-shift),
                minimum_effect_for_80_percent_ppmv=2*bias+(norm.ppf(.95)+norm.ppf(.8))*se,
                **calibrated(z,shift)))
    save('vapor-power.csv',rows)


def passage_tracer():
    traces=pd.read_csv(STUDY/'tracer/figure7-digitized.csv')
    windows=pd.read_csv(STUDY/'tracer/matched-windows.csv')
    rows=[]
    for a in windows[(windows.window=='passage')&(windows.spectrum!='off-plume control')].itertuples():
        trace=traces[traces.seconds_after_2020_utc.between(a.start,a.end)]
        mean=trace.n2o_ppb.mean()
        baseline=mean-a.n2o_ppb
        # Apply published combined scale to each side separately in opposite
        # directions as a stress. Any shared additive offset cancels.
        stress=.27+.0004*mean+.27+.0004*baseline
        rows.append(dict(passage=a.spectrum,n2o_excess_ppbv=a.n2o_ppb,
                         opposing_stress_ppbv=stress,ice_per_tracer_low=a.ice_cm3/(a.n2o_ppb+stress),
                         ice_per_tracer_high=a.ice_cm3/(a.n2o_ppb-stress)))
    save('tracer-specification.csv',rows)


def split_power():
    bounds=pd.read_csv(STUDY/'spectra/subchannel.csv')
    bounds=bounds[(bounds.intervals_per_bin==512)&(bounds.cut_um==2)&(bounds.bound=='upper')]
    rows=[];minimum=[]
    sizes=np.arange(1,5001)
    for group in bounds.itertuples():
        if group.ink=='ink' and group.AEI_multiplier!=1: continue
        p0=group.largest_allowed_fraction
        for fp,fn in [(0.,0.),(.05,.10)]:
            q0=p0+(1-p0)*fp
            reject_at=binom.ppf(1-ALPHA,sizes,q0).astype(int)+1
            attained=binom.sf(reject_at-1,sizes,q0)
            assert np.max(attained)<ALPHA+1e-10
            for p1 in [.30,.50,.60,.70]:
                if p1<=p0: continue
                q1=p1*(1-fn)
                power=binom.sf(reject_at-1,sizes,q1)
                hit=np.flatnonzero(power>=TARGET)
                config=dict(envelope=group.ink,count_scale=group.AEI_multiplier,
                            null_upper=p0, true_fraction=p1,false_large_limit=fp,
                            missed_large_limit=fn)
                minimum.append(dict(**config,first_n=(int(sizes[hit[0]]) if len(hit) else None)))
                for n in [25,50,100,200,500]:
                    j=n-1
                    rows.append(dict(**config,n=n,reject_at=int(reject_at[j]),
                                     false_positive_max=attained[j],power_min=power[j]))
    save('split-power.csv',rows)
    save('split-design.csv',minimum)


if __name__=='__main__':
    indistinguishable_spectra()
    photo_pair()
    vapor_power()
    passage_tracer()
    split_power()

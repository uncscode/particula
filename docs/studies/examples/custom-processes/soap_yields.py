# %% [markdown]
# # Which organic gases does PMCAMx-SR produce?
#
# Changing the biomass-burning scheme changes how much gas reaches CNSB1
# from CNSB2. Why does it leave the initial CAS3 yield from PAR unchanged?
# Three small CPU calculations separate the effects of branching, competing
# oxidants and aging. Each starts with synthetic inputs at the entrance to
# SOAP, after the host gas solve. None advances a chamber or forms particles.
#
# Run the downloaded ZIP from its extracted directory with the development
# version of Particula and Matplotlib. The ZIP includes the two converted
# catalog tables and their manifest. The
# [source audit](../../validation/condensation/gas-chemistry.md#pmcamx-sr-organic-gas-diagnostics)
# identifies the archived routines behind the calculations.
#
# From a source checkout, follow the
# [offline setup](../../../guide/processes/gas-chemistry.md#replay-catalog-100-offline)
# and run `python docs/studies/examples/custom-processes/soap_yields.py`
# from the repository root. Compare the printed ppm losses before
# [transferring CAS3](../coupled-populations/radiation/soap_transfer.py).
# The transfer example starts a new box with its own input mixture.
#
# ## Specify the box at the gas solver return
#
# Start at 298 K and 1013 mb. Hold OH at 10⁻⁷ ppm for one hour.
# Explicit zeros isolate one channel, even where the full host applies
# positive floors. The ten CB05 fluxes control the high-NOₓ weight. For
# these synthetic cases only fluxes 54 and 56 are nonzero and sum to
# 1 ppm/h, so the fraction in 54 sets that weight directly.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import style as mplstyle
from particula import plotting
from particula.dynamics.chemistry.catalog import soap


def box(lock, scheme, high, gases, bins, ozone=0):
    return soap.diagnose_soap(
        lock,
        scheme=scheme,
        temperature=298,
        pressure=1013,
        duration=1,
        gas=dict.fromkeys(soap.GASES, 0) | gases,
        oxidants=dict(O=0, OH=1e-7, O3=ozone, NO3=0),
        bins=dict.fromkeys(soap.BINS, 0) | bins,
        fluxes=dict.fromkeys(soap.FLUXES, 0) | {54: high, 56: 1 - high},
        units=dict(
            temperature="K",
            pressure="mb",
            duration="h",
            mixing_ratio="ppm",
            flux="ppm/h",
        ),
    )


# %% [markdown]
# ## 1. Follow PAR into CAS3
#
# Give the base scheme 1 ppm PAR and empty bins. Compare the tabulated
# CAS3 yield with the amount produced per ppm of calculated PAR oxidation.
# The latter includes a density multiplier of 1.4. Sum over the destination
# bins separately after aging, since freshly produced CAS3 can age to CAS2.
# The calculated PAR loss belongs to a temporary copy. The host already
# updated PAR in CB05 and keeps that value.


# %%
def branching(lock, scheme):
    result = []
    for weight in (0, 0.3, 1):
        call = box(lock, scheme, weight, {"PAR": 1}, {})
        snapshot = next(iter(lock["snapshots"]))
        row = call["precursors"][snapshot + "/SOAP1"]
        raw = row["raw_ppm_per_ppm"]["CAS3"]
        effective = row["gain_ppm"]["CAS3"] / row["scratch_loss_ppm"]
        bins = call["bins_ppm"]
        after = bins["CAS3"]["final"] + bins["CAS2"]["final"]
        print(
            f"B = {weight:.1f}, raw {raw:.5f}, scaled {effective:.6f} ppm/ppm"
        )
        print(f"CAS2 + CAS3 after aging {after:.7g} ppm")
        result.append([weight, raw, effective])
    return result


# %% [markdown]
# ## 2. Let two oxidants compete for OLE
#
# Keep OH fixed and add 0.04 ppm ozone to 1 ppm OLE. Both oxidants now
# draw on the same temporary pool. Allocate its calculated loss by reaction
# rate share. The two independent single-oxidant losses would count some
# of the same OLE twice. Inspect the contribution from each channel.


# %%
def competition(lock, scheme):
    call = box(lock, scheme, 0.3, {"OLE": 1}, {}, ozone=0.04)
    shares = {
        row["oxidant"]: row["scratch_loss_ppm"]
        for row in call["precursors"].values()
        if row["slot"] == "OLE"
    }
    print(
        f"OLE reacted via OH {shares['OH']:.6g} ppm and O₃ {shares['O3']:.6g} ppm"
    )
    return shares


# %% [markdown]
# ## 3. Change just the aging scheme
#
# Start each scheme with 1 ppm CNSB2 (CG20) and zero precursor gases.
# Compare its loss with the gain of CNSB1 (CG19). The difference measures
# an open term in the gas mixing-ratio budget. Read the complete selection
# afresh for each scheme so even identical source labels stay separate.


# %%
def calculate():
    directory = Path("chemistry_catalog")
    base = "pmcamx-soap"
    lock = soap.soap_selection(directory, base)
    yields = branching(lock, base)
    shares = competition(lock, base)
    aging = []
    for scheme in (base, "pmcamx-soap-alt"):
        selection = soap.soap_selection(directory, scheme)
        call = box(selection, scheme, 0.3, {}, {"CNSB2": 1})
        bins = call["bins_ppm"]
        loss = bins["CNSB2"]["aging_loss"]
        gain = bins["CNSB1"]["aging_gain"]
        print(
            f"{scheme} lost {loss:.6f}, gained {gain:.6f}, excess {gain - loss:.6f} ppm"
        )
        aging.append([loss, gain])
    return dict(yields=yields, shares=shares, aging=aging)


# %% [markdown]
# The left panel separates the NOₓ response from the density correction.
# The right panel compares loss and gain at identical OH exposure. Its
# vertical axis measures ppm of gas, so a gap between bars cannot establish
# how much oxygen entered the products.


# %%
@mplstyle.context("particula.default")
def plot_results(report):
    fig, (left, right) = plotting.subplots(1, 2, size="wide")
    weight, raw, scaled = zip(*report["yields"])
    left.plot(weight, raw, "o--", label="Raw")
    left.plot(weight, scaled, "s-", label="Scaled")
    left.set(
        xlabel="High-NOₓ fraction B",
        ylabel="CAS3 yield (ppm/ppm)",
        title="PAR oxidation",
        ylim=(0, 0.008),
    )
    loss, gain = zip(*report["aging"])
    right.bar([-0.18, 0.82], loss, 0.36, label="CNSB2 loss")
    right.bar([0.18, 1.18], gain, 0.36, hatch="//", label="CNSB1 gain")
    right.set_xticks([0, 1], ["Base", "Alternative"])
    right.set(ylabel="Gas amount (ppm)", title="Aging", ylim=(0, 0.49))
    for ax in (left, right):
        plotting.legend(ax)
    plotting.fit(fig)
    plt.show()


if __name__ == "__main__":
    plot_results(calculate())

# %% [markdown]
# ## What changes with the scheme?
#
# A higher NOₓ branch weight halves the raw PAR yield between the endpoints
# in both schemes. In the OLE box, OH dominates despite its much smaller
# mixing ratio because it reacts faster. In the aging box both schemes
# remove about 0.2985 ppm CNSB2. The base case adds roughly 0.0224 ppm
# more CNSB1 than the loss, while the alternative returns one ppm per
# ppm lost. Equal mixing ratios do not establish equal mass.
#
# To adapt the boxes, replace all ten rates together with contemporaneous
# host values and trace each bin through the
# [gas chemistry guide](../../../guide/processes/gas-chemistry.md#inspect-organic-gas-production).
# Before comparing particle measurements, resolve the molecular weights,
# external material sources and sinks, and transfer law independently.

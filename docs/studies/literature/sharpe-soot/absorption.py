# %% [markdown]
# # Compare smoke particles that absorb nearly the same light
#
# Can a second optical measurement distinguish two models of a smoke
# particle? Use an equal-volume sphere for each model. In the first,
# small soot inclusions darken brown carbon. In the second, the organic
# material itself absorbs more light. Compare their predictions for
# scattering as well as absorption.
#
# The input archive contains measurements and derived quantities from
# separate experiments. Read the size and carbon signals for one particle
# collected in Richland, Washington, and a spectrum from FIREX-AQ.
# These are inputs for a sensitivity test. Neither experiment measured
# the absorption of this mapped particle at the four wavelengths.

# %%
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from particula.optics import get_cross_sections, get_mie_efficiencies


def source_archive():
    """Locate the tables beside this file or under the Particula checkout."""
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for parent in (start, *start.parents):
            for relative in (
                "source-data.zip",
                "website/public/study-data/sharpe-soot/source-data.zip",
            ):
                path = parent / relative
                if path.is_file():
                    return path
    raise FileNotFoundError("Place source-data.zip beside this example.")


with ZipFile(source_archive()) as archive:
    bands = pl.read_csv(archive.read("bands.csv"))
    inventory = pl.read_csv(archive.read("inventory.csv"))
    rays = pl.read_csv(archive.read("rays.csv"))
    jumps = pl.read_csv(archive.read("cross_sections.csv"))
    fire = pl.read_csv(archive.read("wildfire.csv"))

# %% [markdown]
# ## Check the four-energy classification
#
# Sum the signal on the 73 rays marked in the earlier archive.
# The four values are pre-edge corrected and divided by the maximum
# of the summed spectrum. The graphite reference is from Figure S3
# of Sharpe et al. The two thresholds are 0.35 and 0.1.

# %%
marked = bands.filter(field=93, particle=7, group="tag").sort("ev")
depth = marked["od_sum"].to_numpy()
depth = depth - depth[0]
a, c, g, j = np.interp(
    [285.4, 288.5, 307, 320], marked["ev"], depth / depth.max()
)
aromatic = a / j / 2.338
soot_index = (g - c) * g * a / ((g + c) * j)
print(f"Graphite comparison {aromatic:.3f}, Soot Index {soot_index:.3f}")

# %% [markdown]
# The average clears the first threshold but falls below the second.
# How much would absorption change if some of this signal came from
# an inclusion under a coating?
#
# ## Assign a fraction of the carbon signal
#
# Use the volume of object 7 in scan 093 from one reconstruction.
# The oxygen comparison in the study motivates assigning 20% of the
# carbon edge jump in the marked pixels to pure carbon. Multiply that
# signal by the area of one pixel in m² and divide by the tabulated
# change in cross section per carbon atom. Convert atoms to kg, then
# to volume using 1,800 kg/m³. The assumed fraction and density control
# the answer. Counting marked pixels alone cannot give a mass.

# %%
particle = inventory.filter(
    (pl.col("field") == 93) & (pl.col("particle") == 7)
).row(0, named=True)
volume = (particle["a_org_nm3"] + particle["a_soot_nm3"]) * 1e-27
radius = (3 * volume / (4 * np.pi)) ** (1 / 3)
pixel_area = (particle["pitch_nm"] * 1e-9) ** 2
signal = rays.filter(pl.col("tag") == 1)["jump"].sum()
step = jumps.filter(pl.col("element") == "c")["carbon_m2"].item()
atoms = 0.20 * signal * pixel_area / step
soot_mass = atoms * 12.011 * 1.6605390666e-27
fraction = soot_mass / (1800 * volume)
print(f"Volume-equivalent diameter {2e9 * radius:.1f} nm")
print(f"Assigned soot {soot_mass * 1e18:.2f} fg, {fraction:.2%} by volume")

# %% [markdown]
# ## Hold the size fixed and change the optical material
#
# For the first sphere, use the Maxwell–Garnett mixing rule for spherical
# inclusions in a host. The host loss index follows the Richland fit.
# For the second, take the entire set of four loss indices from one
# FIREX-AQ spectrum and pair them with the reported mean real index.
# Particula takes radius and vacuum wavelength in meters. Check that
# absorption and scattering sum to extinction at every wavelength.

# %%
sample = fire.filter(pl.col("sample") == "C3_16").sort("wave")
wave_nm = sample["wave"].to_numpy()
host = 1.49 + 0.056j * (550 / wave_nm) ** 0.49
soot = 1.95 + 0.79j
p = fraction * (soot**2 - host**2) / (soot**2 + 2 * host**2)
mixture = np.sqrt(host**2 * (1 + 2 * p) / (1 - p))
dark = 1.31 + 1j * sample["k"].to_numpy()


def optics(index):
    """Return the two cross sections in square micrometers."""
    radii = np.full_like(wave_nm, radius, dtype=float)
    efficiencies = get_mie_efficiencies(radii, wave_nm * 1e-9, index)
    cross = get_cross_sections(efficiencies, radii)
    np.testing.assert_allclose(
        cross.absorption + cross.scattering, cross.extinction, rtol=1e-10
    )
    return 1e12 * np.array([cross.absorption, cross.scattering])


assigned = optics(mixture)
organic = optics(dark)

# %% [markdown]
# ## Scattering distinguishes these two spheres
#
# Divide each prediction for the darker host by the corresponding
# prediction with soot. A ratio near one means the measurements would
# need high precision to separate the two models. The shaded band marks
# a descriptive 10% difference relative to the sphere with soot.

# %%
ratio = organic / assigned
print(f"Largest absorption difference {abs(ratio[0] - 1).max():.1%}")
print(f"Largest scattering deficit {1 - ratio[1].min():.1%}")

fig, ax = plt.subplots(figsize=(6.3, 3.45), layout="constrained")
ax.axhspan(0.9, 1.1, color="#E7EEEB")
ax.axhline(1, color="#617679", lw=1, ls=":")
ax.plot(wave_nm, ratio[0], "o-", label="Absorption", color="#135963")
ax.plot(wave_nm, ratio[1], "s--", label="Scattering", color="#A44D21")
ax.set(
    xlabel="Wavelength (nm)",
    ylabel="Darker host / host with soot",
    xticks=wave_nm,
    ylim=(0, 1.2),
)
ax.legend(loc="center")
if plt.get_backend().lower() != "agg":
    plt.show()

# %% [markdown]
# The absorption ratio stays within the shaded band at all four wavelengths.
# The darker organic sphere scatters much less light. Try changing its
# real index from 1.31 to 1.49 while keeping the same loss spectrum.
# That substitution tests sensitivity to an assumed material property.
# A measurement of scattering alone cannot establish the presence of soot.

# %% [markdown]
# # Check the ice budget for two matching optical spectra
#
# At 20:34:53 UTC the chase aircraft reported a size distribution and a
# crystal count relative to the exhaust tracer. How much frozen water could
# give that signal? Two parcel mixtures reproduce the same optical spectrum.
# Here we reconstruct their ice inventories from the individual parcels and
# compare all 20 optical channels with the digitized flight spectrum.
#
# Use the data ZIP beside this script, or run from a Particula checkout.

# %%
import csv
from io import TextIOWrapper
from math import fsum, isclose
from pathlib import Path
from zipfile import ZipFile


def find_archive():
    """Locate the study ZIP in a download or a repository checkout."""
    here = Path(globals().get("__file__", ".")).resolve().parent
    relative = Path("website/public/study-data/braun-contrail-water/study.zip")
    for start in (here, Path.cwd()):
        for parent in (start, *start.parents):
            for candidate in (parent / "study.zip", parent / relative):
                if candidate.is_file():
                    return candidate
    raise FileNotFoundError("Place the Braun study.zip beside this script.")


def matched_cases(archive, filename):
    """Read the refined pair constrained to the same optical channel counts."""
    with archive.open("pulse/optics/" + filename) as stream:
        table = csv.DictReader(TextIOWrapper(stream, encoding="utf-8"))
        return [
            row for row in table if row["criterion"] == "equal native channels"
        ]


# %% [markdown]
# Each row of the member table describes one simulated parcel. The source
# fractions sum to one for each reconstruction. Multiplying each parcel's
# ice inventory by its fraction gives its contribution per equivalent
# kilogram of hydrogen. The emulator released 8.938 kg of water on that basis.

# %%
with ZipFile(find_archive()) as archive:
    members = matched_cases(archive, "refined-members.csv")
    profiles = matched_cases(archive, "refined-profiles.csv")
    channels = matched_cases(archive, "refined-channels.csv")

water_released = 8.938
for profile in profiles:
    case = profile["extremum"]
    parcels = [row for row in members if row["extremum"] == case]
    weights = [float(row["source_fraction"]) for row in parcels]
    assert isclose(fsum(weights), 1.0, abs_tol=1e-8)
    ice = fsum(w * float(row["ice_kg"]) for w, row in zip(weights, parcels))
    assert isclose(ice, float(profile["mass_kg_per_kg"]), rel_tol=1e-8)
    print(
        f"{case.capitalize()} ice inventory: {ice:.2f} kg per equivalent kg H₂ "
        f"({ice / water_released:.2f} times the emitted water)"
    )

# %% [markdown]
# Each measured channel contains a fraction of the detected crystals.
# Compare each simulated histogram with the flight and then with its partner.
# Total variation is half the sum of absolute differences in channel fraction.
# For example, a value of 0.01 means moving 1% of the total count between
# channels would reconcile the spectra.


# %%
def spectrum(case):
    rows = [row for row in channels if row["extremum"] == case]
    return {float(row["lower_um"]): float(row["refined"]) for row in rows}


low, high = spectrum("low"), spectrum("high")
flight = {
    float(row["lower_um"]): float(row["target_empirical"]) for row in channels
}
assert len(flight) == 20 and low.keys() == high.keys() == flight.keys()
for name, result in (("Low", low), ("High", high)):
    discrepancy = 0.5 * fsum(abs(result[key] - flight[key]) for key in flight)
    print(f"{name} case, total variation against flight: {discrepancy:.7f}")

largest_difference = max(abs(low[key] - high[key]) for key in flight)
print(
    f"Largest difference between the cases in one channel: {largest_difference:.2g}"
)

# %% [markdown]
# The two calculated ice inventories fall on opposite sides of the release.
# The largest discrepancy between their predicted fractions is less than one
# part in ten billion. Distinct crystal sizes can produce the same collected
# light. The fraction of water supplied by the ambient air therefore remains
# open even when two models agree this closely on the probe signal.
# [Return to the study](index.md) · [Reproduce the calculations](reproduction.md)

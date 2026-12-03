# %% [markdown]
# # Does a close C8 prediction recover the change from C7?
#
# Xiong et al. reported activation-derived κ for particles coated with sodium
# sulfonates. Compare two coatings on the same salt at the same dry organic
# volume. At fixed dry diameter, higher κ means less supersaturation is needed
# for activation. The matched differences below use the reported mixture means.

# %%
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def locate_archive():
    """Locate the compressed study tables in a checkout or source download."""
    relative = Path("website/public/study-data/xiong-coated-salt/plot-data.zip")
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for directory in (start, *start.parents):
            if (directory / relative).is_file():
                return directory / relative
    raise FileNotFoundError("Extract the study download before running.")


def compare(host="AS", organic_fraction=0.70):
    """Compare the measured and additive C8 minus C7 mean κ."""
    with ZipFile(locate_archive()) as archive:
        with archive.open("activation.csv") as stream:
            data = pd.read_csv(stream)
    matched = data[
        (data.host == host) & (data.v == organic_fraction)
    ].set_index("chain")
    for column, name in [("target", "Measured"), ("published", "Additive")]:
        c7, c8 = matched.at[7, column], matched.at[8, column]
        print(f"{name:8}  C7 {c7:.2f}  C8 {c8:.2f}  change {c8 - c7:+.2f}")


# %% [markdown]
# Compare the 70%-organic sulfate particles first, then lower the organic
# fraction. Both comparisons use the same definition of κ. The second changes
# how much salt is available for water uptake.

# %%
if __name__ == "__main__":
    for fraction in (0.70, 0.25):
        print(f"Ammonium sulfate, organic dry volume {fraction:.0%}")
        compare(organic_fraction=fraction)

# %% [markdown]
# At 70% organic volume the measured change is positive, even though the
# additive rule predicts a decrease. At 25% the measured change is negative.
# To compare sodium chloride at the same coating fraction, use host="NaCl".
# These data are means over dry sizes. The archived measurements supply no
# covariance for an uncertainty interval on their difference.

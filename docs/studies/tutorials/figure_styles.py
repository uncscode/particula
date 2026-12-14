# %% [markdown]
# # Figure styles and paper layouts
#
# How can we compare size distributions and show the sign of a model error at
# paper size? These illustrations use analytic curves and fields. They show
# visual encodings and physical dimensions rather than chamber measurements.
#
# ## Set up the figures
#
# Activate the package style for this script. The panel helpers return ordinary
# Matplotlib figures and axes. Change individual artist properties as usual.

# %%
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm, to_rgb
from particula import plotting

plt.style.use("particula.default")
diameter = np.geomspace(10, 500, 250)


def profile(center):
    """Return a peak-normalized illustrative size distribution."""
    return np.exp(-0.5 * (np.log(diameter / center) / np.log(1.5)) ** 2)


# %% [markdown]
# ## Square panel and inside legend
#
# Compare the locations of the two peaks on a logarithmic diameter axis.
# Each curve is scaled to a peak of one, so equal heights tell us nothing
# about which sample contains more particles. The short labels fit inside
# the panel at 12 pt. Dashes distinguish the curves in monochrome.

# %%
fig, ax = plotting.subplots()
for center in (50, 120):
    ax.semilogx(diameter, profile(center), label=f"{center} nm")
ax.set(xlabel="Particle diameter (nm)", ylabel="Normalized count")
plotting.legend(ax, loc="upper left")
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Wide panel and outside legend
#
# The longer labels move the legend to the right of the 5 × 3.5 inch data
# panel. Use the printed width of the whole figure to decide whether it fits
# a paper column. The code reports that width after fitting the legend.

# %%
fig, ax = plotting.subplots(size="wide")
for center in (30, 60, 100, 180):
    ax.semilogx(diameter, profile(center), label=f"Median diameter {center} nm")
ax.set(xlabel="Particle diameter (nm)", ylabel="Normalized count")
plotting.legend(ax)
plotting.fit(fig)
print("Finished wide figure (inches):", np.round(fig.get_size_inches(), 2))
plt.show()

# %% [markdown]
# The saved figure is 8.35 inches wide. Placing it in a 3.5-inch column
# would shrink its 12 pt tick labels to about 5 pt (12 × 3.5 / 8.35).
# For a single column, try shorter labels and the square panel first.
# [Check the exported size](../../guide/getting-started/figure-styles.md#check-the-exported-size)
#
# ## Magnitude image
#
# Show a synthetic concentration field evolving over time. The labeled colorbar
# uses a logarithmic scale. Deep teal marks larger positive concentrations.
# Keep the grid off for raster fields and specify the image origin explicitly.

# %%
time = np.linspace(0, 6, 180)
height = np.linspace(0, 1, 160)
peak = 0.25 + 0.48 * time / time.max()
field = 10 + 990 * np.exp(-(((height[:, None] - peak) / 0.14) ** 2))
fig, ax = plotting.subplots()
ax.grid(False)
image = ax.imshow(
    field,
    origin="lower",
    aspect="auto",
    extent=(0, 6, 0, 1),
    cmap=plotting.colormap("magnitude"),
    norm=LogNorm(10, 1000),
)
ax.set(xlabel="Elapsed time (h)", ylabel="Height (km)")
fig.colorbar(image, ax=ax, label="Number concentration (cm⁻³)")
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Signed filled contours
#
# Shift the peak up by 0.06 km without changing its amplitude. Subtract
# the original field from the shifted one at each height and time. Rust
# shows where the concentration fell and teal where it rose. Centering the
# color scale at zero makes the direction of the change visible.

# %%
shifted = 10 + 990 * np.exp(-(((height[:, None] - peak - 0.06) / 0.14) ** 2))
difference = shifted - field
limit = 400
fig, ax = plotting.subplots()
ax.grid(False)
contours = ax.contourf(
    time,
    height,
    difference,
    levels=np.linspace(-limit, limit, 17),
    norm=TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit),
    cmap=plotting.colormap("difference"),
)
ax.set(xlabel="Elapsed time (h)", ylabel="Height (km)")
fig.colorbar(contours, ax=ax, label="Number difference (cm⁻³)")
plotting.fit(fig)
plt.show()

# %% [markdown]
# At the start, the peaks lie at 0.25 and 0.31 km. Halfway between them,
# at 0.28 km, the two profiles have the same value. Follow that boundary
# between the bands as the layer rises. A higher reading at a fixed
# altitude can come from motion alone.
#
# ## Read the curves in grayscale
#
# Render the same four strokes at their grayscale luminance. Color conveys the
# series in the website version, and the dash patterns carry it into print.

# %%
fig, ax = plotting.subplots(size="wide")

for center, color in zip(
    (30, 60, 100, 180), plotting.COLORS.values(), strict=True
):
    # Relative luminance in linear sRGB, converted back to display gray.
    rgb = np.array(to_rgb(color))
    linear = np.where(
        rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
    )
    luminance = linear @ [0.2126, 0.7152, 0.0722]
    gray = 1.055 * luminance ** (1 / 2.4) - 0.055
    ax.semilogx(
        diameter, profile(center), color=str(gray), label=f"{center} nm"
    )
ax.set(xlabel="Particle diameter (nm)", ylabel="Normalized count")
plotting.legend(ax, placement="right")
plotting.fit(fig)
plt.show()

# %% [markdown]
# The square and wide examples preserve the space available for data while
# accommodating labels outside it. Choose the sequential scale for amount and
# the diverging scale when a physical reference divides the quantity into two
# interpretations. To adapt the comparison, replace one analytic curve with
# measurements and add error bars in the same series color.

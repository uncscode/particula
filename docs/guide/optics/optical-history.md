---
description: Record extinction and humidity as a time series during a CPU or prepared Warp simulation and read the optical history.
---

# Record an optical history

To see when extinction changes during a simulation, record the bulk optical
coefficient at the wavelengths and cadence of interest. An optical observer
evaluates the live particle population on its own backend. You can save
optical rows frequently and full aerosol snapshots on a separate schedule.

## Record extinction during a CPU run

Run the following from the Particula repository root with the example's
Python dependencies installed, including Matplotlib and Warp. It loads the
closed-box setup from the [10 Hz optical recording example](../../studies/validation/material-properties/optical-recording/dense_optical_history.py)
and runs the calculation on the CPU. Choose a fresh output filename for each
experiment. Here the gas contains a species named `water`, and the particles
grow by taking up water. A fixed, illustrative refractive index isolates the
effect of changing particle geometry on extinction.

```python
from runpy import run_path

from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.optical_recording import (
    OpticalHistory,
    OpticalObserver,
)
from particula.execution.recording import run_until
from particula.optics import OpticalConfig

example = run_path(
    "docs/studies/validation/material-properties/optical-recording/dense_optical_history.py"
)
aerosol, process = example["chamber"]()
owner = CPUSimulation(aerosol, process, time_step=0.125)
config = OpticalConfig([450e-9, 550e-9, 700e-9], particle_index=1.5 + 0.02j)
history = OpticalHistory(
    "optics.sqlite", config, variables=("extinction",), water_vapor="water"
)
observer = OpticalObserver(owner, history, batch_size=32)
run_until(owner, 1.0, optics=observer, optical_initial=True)

```

## Select a channel from the saved wavelengths

Each batch records its vacuum wavelengths in metres. Find the requested
wavelength in that list before slicing the (time, box, wavelength) array.
`OpticalConfig` requires increasing wavelengths. With 450, 550 and 700 nm,
550 nm is the second channel. If a later run records only 550 and 700 nm,
the same lookup finds it in the first column.

```python
import numpy as np
from particula.execution.optical_recording import read_optical_history

for metadata, arrays in read_optical_history("optics.sqlite"):
    wavelengths = np.asarray(metadata["wavelength_m"])
    matches = np.flatnonzero(np.isclose(wavelengths, 550e-9, rtol=1e-12, atol=0))
    if matches.size != 1:
        raise ValueError(f"Expected one 550 nm channel; saved wavelengths (m): {wavelengths}")
    time_s = arrays["time"]
    extinction_550 = arrays["extinction"][:, 0, matches.item()]  # m⁻¹ in the first box
    rh = arrays["relative_humidity"][:, 0]
    print(time_s[0], time_s[-1], extinction_550[0], extinction_550[-1])
```

The initial observation and eight 0.125 s steps give nine samples. At
550 nm, extinction rises from 0.00282 to 0.00313 m⁻¹ during the first second.
If 550 nm is absent, use the listed channels to choose a recorded wavelength
or calculate the missing channel from a saved aerosol state.

## Interpret relative humidity

Set `water_vapor` to the gas species name for water to record
`relative_humidity` on the (time, box) axes. Omit it if the gas has no
water species. The recorder divides the water vapor partial pressure by
the Buck saturation pressure at the current gas temperature. A value of
0.83 means 83% RH.

On both CPU and prepared Warp runs, the recorder uses **ice below 273.15 K**
and **liquid water at or above 273.15 K**, regardless of the
[phase selected for condensation](../processes/condensation.md#water-phase-and-numerical-accuracy).
Below 273.15 K, a value above one means the air is supersaturated over ice
but can still be subsaturated over supercooled liquid water.

For a synthetic example, take air at 222 K with a water vapor partial
pressure of 4.098 Pa. The Buck saturation pressure over ice is about
3.415 Pa, so the recorder gives an RH of 1.20. For the same air,
[Eq. 10 of Murphy and Koop (2005)](https://doi.org/10.1256/qj.04.94)
gives a saturation pressure of about 5.526 Pa over supercooled liquid
water. Relative to liquid water, the RH is 4.098 / 5.526 ≈ 0.742.

## Compare extinction with an instrument average

Suppose the instrument reports a one-second mean at 550 nm. The final
sample describes the end of the interval. To estimate the mean, use the
nine saved values in the first box and assume extinction changes linearly
between consecutive observations. Each pair contributes its average
extinction multiplied by the elapsed time between the two observations.
Divide the sum by the full second.

For the run above, the eight intervals give a mean of 0.002979 m⁻¹.
Using the last sample alone would give 0.003125 m⁻¹, about 4.9% higher.
When an interval crosses a storage batch boundary, pair the last row of
one batch with the first row of the next. Check the timestamps for gaps
before interpolating across them.

## Choose the sampling interval and optical properties

The default dense schedule observes each completed step. Set
`optical_initial=True` to include the initial state. For a sparse history,
supply `optical_output_times` in seconds. A CPU simulation may shorten a cycle
to reach a requested time. For a prepared Warp simulation, bind the observer
to the prepared owner and pass it to `run_prepared` with the same optical
arguments. Its requested times must lie on the existing fixed step grid.
For manual sampling, call `observer.record()` at the accepted states you
want and `observer.flush()` before closing the owner.

If water uptake also changes refractive index, replace `particle_index` with
`species_index`. Supply one row per wavelength and one column per material
in particle order, including water. The observer uses current material
volume fractions and the Lorentz–Lorenz function of each dielectric constant
to calculate the homogeneous mixture index.

For a CPU radius PDF, set [`pdf_radius="material"`](population-extinction.md#choose-the-sphere-radius-after-condensation-or-evaporation)
in `OpticalConfig` to follow size changes as well. Histories without this
setting use the grid nodes as optical radii. Start a new file if you
change this choice.

### Check the material order at the first observation

The [recording example](../../studies/validation/material-properties/optical-recording/dense_optical_history.py)
stores water first and solute second. Each seed starts with 0.35 m³ of
water per m³ of solute, so the water fraction of the wet particle is
0.35 / 1.35, about 25.9%. At 550 nm the matching row of
`example["SPECIES_INDEX"]` is `[1.333, 1.56 + 0.020j]`. Swapping these
columns would assign the absorbing index to water.

To test the pairing, rerun the CPU setup above with a fresh chamber
and a new history filename. In `OpticalConfig`, replace the fixed
`particle_index` argument with `species_index=example["SPECIES_INDEX"]`.
Read the new file at 550 nm. Extinction now rises from 0.002784 to
0.002940 m⁻¹ over the same second. The fixed-index run ends at
0.003125 m⁻¹. Both runs use the same growth calculation, so the
difference measures the effect of the optical assumptions.

### Check a saved batch

Complete batches retain wavelengths, units, index configuration and any
provenance you supply. On CUDA the observer transfers bulk coefficients,
status and any requested RH in batches. Set `coefficient_capacity` high
enough for the simulated size range to bound the Mie workspace. An
insufficient capacity raises an error when the batch is checked.
For an independent check, save a few aerosol snapshots and reconstruct the
[population extinction](population-extinction.md) at the same times and wavelengths.

## Record statistical particle optics

`OpticalObserver` records homogeneous spheres on native CPU and coupled
prepared Warp runs. CPU sampling integrates all stored ranks. Prepared
sampling uses the resident nodes and their solver material order, including
the liquid-water lane. Check the recorded `quadrature`, `water_index`,
`dry_species` and `box_ids` before comparing records. For gas-only prepared
chemistry the resident nodes are subgroup means, even though a snapshot
retains the full fit. Use a CPU snapshot for
[core-shell optics](population-extinction.md#choose-a-statistical-optical-model).

---
description: Install Particula, run a first aerosol simulation in Python, and choose particle populations, physical processes, and CPU or GPU execution.
---

# Guide

Start with a small CPU simulation, or [explore by scientific topic](topics/index.md)
to connect a research question with explanations, examples, and model choices.

## Start here

If you are choosing hardware or dependencies for your first run, the CPU
example needs Python 3.12 or newer and the core package. Add the plotting
extra to save the growth figure. For a GPU study, check which processes
support your execution path before preparing the aerosol on device.
[GPU support matrix](gpu/support.md)

1. [Install Particula](getting-started/installation/index.md).
2. [Run a first CPU simulation](getting-started/first-simulation.md).
3. Learn [container construction](data-model/construction.md)
   and [state access and ownership](data-model/ownership.md).
4. Choose a [scientific process](processes/index.md)
   and a related [example](../studies/index.md).

## Choose a path

| Task | Read next |
| --- | --- |
| Find the science behind a research question | [Explore topics](topics/index.md) |
| Compare processes under instrument uncertainty | [Experimental design](experimental-design.md) |
| Make publication figures | [Figure styles and paper sizes](getting-started/figure-styles.md) |
| Set up agent plugins | [Agent plugins](agent-plugins/index.md) |
| Find observations, reanalysis or terrain and check access requirements | [Data sources](data-sources/index.md) |
| Configure particle, gas, and environment state | [Data model](data-model/index.md) |
| Record selected output and continue a saved run | [Recording and restart](getting-started/recording-restart.md) |
| Simulate growth, collisions, sources, or losses | [Processes](processes/index.md) |
| Use explicit Warp transfers and device execution | [GPU selection](gpu/backend-selection.md), then [resident checkpoints](gpu/resident/checkpoints.md) |
| Capture a resident loop on native CUDA | [Graph-capture runbook](gpu/resident/graph-capture.md) |
| Calculate spectra, polarization and cloud optical depth | [Optics](optics/index.md) |
| Upgrade an existing study | [Particle populations in 0.4.0](migration/v0.4.0/index.md) or [native aerosol containers in 0.3.0](migration/v0.3.0/index.md) |

CPU process examples are the first-use path. Direct Warp examples require
explicit transfers; resident execution has additional lifecycle rules. Native
CUDA capture has no CPU fallback. See each guide's supported scope before
combining execution paths.

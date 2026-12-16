---
description: Install Particula, run a first aerosol simulation in Python, and choose particle populations, physical processes, and CPU or GPU execution.
---

# Guide

Start with a small CPU simulation, or [explore by scientific topic](topics/index.md)
to connect a research question with explanations, examples, and model choices.

## Start here

Use Python 3.12 or newer and the recommended research tools to save the
growth figure from the first CPU example. The calculation itself needs
only the core package. For a GPU study, check [device and process support](gpu/support.md)
before preparing the aerosol on device.

1. [Install Particula](getting-started/installation/index.md).
2. [Run a first CPU simulation](getting-started/first-simulation.md).
3. Learn [container construction](data-model/construction.md)
   and [state access and ownership](data-model/ownership.md).
4. Choose a [scientific process](processes/index.md)
   and a related [example](../studies/index.md).

To analyze one simulation several ways, see [SSH and reusable Compute results](getting-started/compute-results.md).

## Plan when to change the environment and record the response

Suppose a chamber warms abruptly at 5 s and you want to compare particle
growth before and after the change. For an adaptive condensation run,
choose three times independently.

| Decision | Example | Where to set it |
| --- | --- | --- |
| When does the chamber change? | Put a step in temperature at 5 s. | [Environmental history](getting-started/recording-restart.md#apply-a-reproducible-environmental-history) |
| When do you need measurements? | Request 4, 5 and 6 s to see the state on either side of the jump and at the jump itself. | [Recording at physical times](getting-started/recording-restart.md#record-selected-variables-at-physical-times) |
| When should the run end? | Advance to 10 s. The recorder also saves that final state. | [Continuous condensation](processes/numerical-integration.md#integrate-continuous-condensation) |

Check the recorded times against `[4, 5, 6, 10]` s. At 5 s the new
temperature is already visible, while the particles have just finished
evolving under the earlier temperature. Use the change from 5 to 6 s to
measure the first second of growth under the warmer conditions. Add 0 s
to the requested times if you also need the initial state.

## Choose a path

| Task | Read next |
| --- | --- |
| Find the science behind a research question | [Explore topics](topics/index.md) |
| Compare processes under instrument uncertainty | [Experimental design](experimental-design.md) |
| Make publication figures | [Figure styles and paper sizes](getting-started/figure-styles.md) |
| Set up agent plugins | [Agent plugins](agent-plugins/index.md) |
| Find observations, reanalysis or terrain and check access requirements | [Data sources](data-sources/index.md) |
| Configure particle, gas, and environment state | [Data model](data-model/index.md) |
| Plan a local job and recover verified results | [Local Compute](getting-started/local-compute.md) |
| Queue personal simulations and recover a sweep | [Personal worker](getting-started/worker-compute.md) |
| Run an isolated CPU recipe and a child histogram offline | [Isolated local CPU queue](getting-started/shared-local.md) |
| Rehearse shared submission without execution | [Offline recipe admission](getting-started/shared-admission.md) |
| Submit a cluster job and verify each array task | [Slurm and ARM Cumulus](getting-started/slurm-compute.md) |
| Review a personal Colab pilot and cleanup | [Colab Compute](getting-started/colab-compute.md) |
| Run offline simulation sweeps and rebin saved populations | [Simulation recipes](getting-started/simulation-recipes.md) |
| Record selected output and continue a saved run | [Recording and restart](getting-started/recording-restart.md) |
| Simulate growth, collisions, sources, or losses | [Processes](processes/index.md) |
| Use explicit Warp transfers and device execution | [GPU selection](gpu/backend-selection.md), then [resident checkpoints](gpu/resident/checkpoints.md) |
| Capture a resident loop on native CUDA | [Graph-capture runbook](gpu/resident/graph-capture.md) |
| Calculate spectra, polarization and cloud optical depth | [Optics](optics/index.md) |
| Upgrade an existing study | [Installation profiles in 0.5.0](getting-started/installation/index.md#migrate-an-existing-environment), [particle populations in 0.4.0](migration/v0.4.0/index.md) or [native aerosol containers in 0.3.0](migration/v0.3.0/index.md) |

CPU process examples are the first-use path. Direct Warp examples require
explicit transfers; resident execution has additional lifecycle rules. Native
CUDA capture has no CPU fallback. See each guide's supported scope before
combining execution paths.

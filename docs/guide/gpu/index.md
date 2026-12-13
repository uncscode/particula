# GPU execution

Start with the [prepared simulation workflow](prepared.md): construct a native
CPU aerosol, upload once, evolve supported processes on CUDA, and download a
detached snapshot for analysis. CUDA requires an available NVIDIA GPU and
compatible driver. Device selection is explicit. Direct kernels remain
available for manual resource control.

## Install Warp for your project

For **0.5.0 and later, once published**, add Warp to the research profile
in the environment where you will run the simulation.

```bash
python -m pip install "particula[standard,gpu]>=0.5.0"
```

Use `particula[gpu]>=0.5.0` for a minimal installation or
`particula[full,gpu]>=0.5.0` for archive readers too. From a development
checkout, use `python -m pip install -e ".[standard,gpu]"`.
The current [0.4.1 release](../getting-started/installation/index.md)
already includes Warp.

Prepared execution and direct kernels need Warp even for `device="cpu"`.
Warp CPU can run on Apple silicon. Intel macOS lacks a compatible Warp
wheel. Native CPU calculations in the new profiles run without Warp.

## Identify the device before choosing a workflow

Run this check with the Python interpreter that will run your simulation.
It lists the NVIDIA devices Warp can use in that environment, including
the alias you can pass to Particula.

```python
import warp as wp

wp.init()
devices = wp.get_cuda_devices()
for device in devices:
    print(device.alias, device.name)
if not devices:
    print("Warp found no CUDA device in this Python environment.")
```

If the list is empty, use the [first CPU simulation](../getting-started/first-simulation.md)
to exercise the model on the host, or [diagnose CUDA availability](troubleshooting.md)
before attempting a GPU run. If Warp lists a device such as `cuda:0`, match your
particle representation and process to the [support matrix](support.md) before
allocating state. For a supported process, pass the listed alias to `prepare`.
A direct-kernel calculation additionally requires you to upload its input arrays
and decide when to read the updated values back.

| Task | Guide |
| --- | --- |
| Run native aerosol processes on CUDA | [Prepared simulations](prepared.md) |
| Choose the supported execution path | [Execution](execution.md), [support matrix](support.md), [backend selection](backend-selection.md) |
| Measure CPU and GPU time and plot your results | [Profile on your own machine](prepared.md#profile-and-plot-timings-on-your-own-machine), [scale toward the GPU memory limit](prepared.md#scale-particle-count-toward-the-gpu-memory-limit) |
| Move state between CPU and Warp | [Transfers](transfers.md) |
| Manage fixed-capacity particle storage | [Slots](slots.md), [capacity exhaustion](slot-exhaustion.md) |
| Configure direct condensation | [Condensation](direct/condensation.md), [configuration](direct/condensation-configuration.md) |
| Configure direct coagulation | [Coagulation](direct/coagulation.md), [configuration](direct/coagulation-configuration.md) |
| Apply direct dilution or wall loss | [Dilution and wall loss](direct/dilution-and-wall-loss.md) |
| Inspect, finalize, or restart a resident session | [Checkpoints](resident/checkpoints.md) |
| Capture a stable resident loop on native CUDA | [Graph capture](resident/graph-capture.md) |
| Diagnose rejected calls | [Troubleshooting](troubleshooting.md) |

Use the [GPU examples](../../studies/tutorials/working-with-gpu/index.md) for runnable entry points.
CUDA capture has no CPU fallback. [Qualification gates](../../studies/validation/workflows-and-releases/graph-capture/index.md)
remain separate from implementation support and do not provide measured
performance recommendations.

---
title: Backend Selection and Explicit CPU Fallback
---

# Backend Selection and Explicit CPU Fallback

`particula.execution` provides a frozen, dependency-neutral value API for
declaring and selecting a registered execution adapter. It is separate from
the supported experimental `particula.gpu` containers, explicit-transfer
helpers, and direct kernels. See [Data Containers and GPU
Foundations](../data-model/index.md), the [execution guide](execution.md#execution),
and [GPU resident checkpoints](resident/checkpoints.md).

## Stable public values

The ordered public surface is exactly:

1. `Backend`, `Device`, `Process`, `Capability`, `CapabilityRequirements`,
   `CapabilityDeclaration`, `CapabilityMatrix`, `ExecutionRequest`,
   `ExecutionAdapter`, `ExecutionContext`
2. `ExecutionCapabilityReason`, `ExecutionCapabilityError`,
   `UnknownExecutionTargetError`, `UnavailableExecutionTargetError`,
   `UnsupportedExecutionRequestError`, `UnknownBackendError`,
   `UnknownDeviceError`, `UnavailableRuntimeError`, `UnavailableDeviceError`,
   `UnsupportedProcessError`, `UnsupportedCapabilityError`,
   `InvalidExecutionStateError`, `FallbackDisallowedError`
3. `FallbackPolicy`, `FallbackBoundary`, `CPUStateAuthority`

Availability and fallback mechanics, adapters, resident session and checkpoint
seams, registries, and GPU sidecars are concrete-module-only. They are not a
general high-level execution API and must not be imported through the stable
value surface.

### CPU-only selection example

This executable example only registers and selects a local adapter. It neither
invokes the adapter nor resolves availability or fallback.

```python
from particula.execution import (
    Backend,
    CapabilityDeclaration,
    CapabilityMatrix,
    CapabilityRequirements,
    Device,
    ExecutionContext,
    ExecutionRequest,
    Process,
)


class LocalAdapter:
    calls = 0

    def execute(self) -> None:
        self.calls += 1
        raise RuntimeError("Selection must not invoke this adapter.")


device = Device(Backend.CPU, "cpu")
process = Process("condensation")
requirements = CapabilityRequirements(frozenset())
matrix = CapabilityMatrix(
    frozenset({CapabilityDeclaration(device, process, requirements)})
)
context = ExecutionContext(matrix)
adapter = LocalAdapter()
context.register_adapter(process, Backend.CPU, adapter)
request = ExecutionRequest(Backend.CPU, device, process, requirements)

assert context.resolve(request) is adapter
assert adapter.calls == 0
```

### Check a combination of requested features

When a calculation needs two capabilities together, test the combination
before registering the run. A declaration for each feature individually
does not establish support for using both in the same invocation. With the
CPU device and process from the preceding example, this local catalogue
illustrates the distinction using two example capability names.

```python
from particula.execution import Capability

heat = Capability("latent_heat")
surface = Capability("variable_surface")
heat_only = CapabilityRequirements(frozenset({heat}))
surface_only = CapabilityRequirements(frozenset({surface}))
together = CapabilityRequirements(frozenset({heat, surface}))
catalogue = CapabilityMatrix(frozenset({
    CapabilityDeclaration(device, process, heat_only),
    CapabilityDeclaration(device, process, surface_only),
}))

assert catalogue.supports(device, process, heat_only)
assert catalogue.supports(device, process, surface_only)
assert not catalogue.supports(device, process, together)
```

The reverse question matters too. If the only declaration includes
both features, can you request heat alone? Check the same three requests
against that catalogue, using the empty `requirements` from the
[selection example](#cpu-only-selection-example) as a control.

```python
combined_only = CapabilityMatrix(
    frozenset({CapabilityDeclaration(device, process, together)})
)
assert combined_only.supports(device, process, together)
assert not combined_only.supports(device, process, heat_only)
assert not combined_only.supports(device, process, surface_only)
assert combined_only.supports(device, process, requirements)
```

A nonempty request must match a declaration exactly, even when it asks
for fewer features. The empty request checks only that the process has
a declaration on this device. Keep the scientific requirements intact
when [resolving the adapter](execution.md#execution-selection). Clearing
them would hide a missing configuration.

## Availability and fallback boundaries

`particula.execution.availability.resolve_availability()` is concrete-only. Its
immutable decision resolves in this exact order: complete provider registry,
target recognition, process declaration, capability declaration, lazy runtime
availability, device availability, then request-associated state. It neither
selects an adapter nor executes, transfers, synchronizes, allocates execution
resources, or mutates state.

| Reason | Caller action |
| --- | --- |
| `UNKNOWN_BACKEND` | Reject; correct the declared backend. |
| `UNKNOWN_DEVICE` | Reject by default; explicit CPU policy is eligible. |
| `RUNTIME_UNAVAILABLE` | Reject by default; explicit CPU policy is eligible. |
| `DEVICE_UNAVAILABLE` | Reject by default; explicit CPU policy is eligible. |
| `PROCESS_UNSUPPORTED` | Reject by default; explicit CPU policy is eligible. |
| `CAPABILITY_UNSUPPORTED` | Reject by default; explicit CPU policy is eligible. |
| `INVALID_STATE` | Reject; establish a valid caller-owned boundary. |
| `FALLBACK_DISALLOWED` | Reject; correct policy, authority, or boundary. |

`FallbackPolicy.RAISE` is default-deny. `FallbackPolicy.CPU` permits one
canonical CPU dispatch only for an eligible reason, exact
`CPUStateAuthority.CPU_AUTHORITATIVE` state, and a visible
`FallbackBoundary.PRE_UPLOAD` or caller-asserted `FallbackBoundary.RESTORED`
boundary. Fallback provenance is separate from and does not change native
result metadata. Adapter, kernel, and runtime errors after invocation propagate
without CPU retry.

<span id="resident-boundary-illustration-non-executed-pseudocode"></span>

### Which copy can continue after a failed request?

- **Before upload.** If the target device is unavailable and the native CPU
  aerosol still holds the current state, a caller using the fallback API can
  explicitly request CPU fallback with the pre-upload boundary. The ordinary
  prepared simulation raises when its requested device is unavailable.
- **After device steps.** The initial CPU aerosol still describes the start
  of the run. At a valid observation boundary, obtain the current state and
  explicitly restore CPU authority before issuing a separate CPU request.
  A [resident checkpoint](resident/checkpoints.md) is for continuation on
  its matching device.
- **After an adapter or kernel raises during execution.** The failure
  propagates. The process may already have written part of its output. Use
  the last known good checkpoint or CPU state to establish a fresh starting
  point before attempting another run.

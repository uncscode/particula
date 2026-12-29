# Calibrate instrument signals and prescribe a measurement product

A particle counter reports a detector count rate. To calculate particles per
cubic centimetre of sampled air, pair that rate with the air flow through the
counter during each reading. A Particula measurement process binds its inputs
by physical quantity and unit. The same process can use another lab's flow
meter when its product satisfies that contract.

Install the CPU measurement dependencies with `pip install "particula[data]"`.
The Python snippets below run in order from the Particula checkout and use the
synthetic counter and flow-meter files in `docs/data/measurement-processing/`.
The [worked two-instrument example](../../studies/examples/calibrated_particle_count.py)
includes those files in its download. See the [import guide](measurements.md)
to adapt a profile to a real logger.

## Register the voltage-to-flow calculation

Suppose a calibration certificate relates voltage $U$ to sample flow $Q$
through $Q = aU + b$. Express $a$ in L/min/V and $b$ in L/min. At 2 V,
$a = 0.30$ L/min/V and $b = 0$ L/min give 0.60 L/min. Register a callable
that returns a Polars expression. At execution its arguments are expressions
for measured values and the coefficients in effect at each timestamp.
The caller supplies the registry and chooses the Python code it contains.

```python
from pathlib import Path

from particula.data import (
    Calibration, Deployment, FieldContract, MeasurementProcess, OperationRegistry,
)
from particula.instruments import Instrument, ParticleCounter

def linear_flow(signal, *, slope, intercept):
    return slope * signal + intercept

registry = OperationRegistry()
registry.register(MeasurementProcess(
    "lab.flow.linear", "1",
    inputs={"signal": FieldContract("voltage", "V")},
    output=FieldContract("volumetric_flow", "L/min"),
    output_field="sample_flow",
    implementation=linear_flow,
    coefficient_units={"slope": "L/min/V", "intercept": "L/min"},
))
```

Give the operation a qualified name and version. The registry rejects a
duplicate pair. If the implementation or its interpretation changes, give
the new implementation a new version for replay. `registry.describe()`
returns an editable copy of the role names, quantities, units, execution mode
and parameter schemas. Use single underscores in names such as `sample_flow`.
Particula uses double underscores to separate roles in nested parent scan IDs.
For a custom process with additional settings,
supply its JSON Schema through `parameter_schema`. Use
`FieldContract("voltage", "V", field="sensor_voltage")` when an export has
several voltage fields and only one can drive the calibration.

## Bind a deployment and select the certificate

Keep the certificate's source, units, effective dates and reference with
the flow meter that it calibrates. This configuration uses one certificate
throughout the synthetic experiment. The half-open interval includes its
UTC start and ends just before its UTC stop.

```python
source = Path("docs/data/measurement-processing")
certificate = Calibration(
    reference="flow-cal-17", operation="lab.flow.linear",
    start="2024-01-01T00:00:00Z", stop="2024-01-01T00:00:05Z",
    coefficients={"slope": 0.30, "intercept": 0.0},
    units={"slope": "L/min/V", "intercept": "L/min"},
    source="Synthetic bench certificate 17",
)
meter = Instrument(
    source / "flow-profile.yaml",
    deployment=Deployment("flow-meter", inlet="inlet", volume_basis="ambient",
                          calibrations=(certificate,)),
    registry=registry,
)
counter = ParticleCounter(
    deployment=Deployment("counter", inlet="inlet", volume_basis="ambient"),
    registry=registry,
)
voltage = meter.read(source / "flow.csv", as_product="voltage")
rate = counter.read(source / "counter.csv", as_product="rate")
calibrate = meter.process("lab.flow.linear", version="1").configure(
    calibration="flow-cal-17"
)
flow = calibrate.execute(signal=voltage)
```

If several revisions belong to a certificate series, give them distinct
`reference` values and a common `group`. Pass that group to `configure`.
Each reading receives the coefficients for its timestamp and retains the
selected reference. An observation at a shared boundary uses the later
certificate. A gap covering an observation or an overlap in the selected
records raises an error. Register different coefficients for a second
deployment even when it uses the same processing code.

For a new delimited instrument, pass its YAML or JSON profile to `Instrument`.
Declare the physical quantity, source unit and output unit for each channel.
A logger that writes millivolts can declare `mV` at the source and `V` at the
output.

For an electrometer, set `quantity` to `electric_current`. Both `source_unit`
and `output_unit` accept amperes (`A`) or femtoamperes (`fA`). With `fA` as
the source and `A` as the output, readings of −2, 0 and 3 fA become
−2 × 10⁻¹⁵, 0 and 3 × 10⁻¹⁵ A. The import preserves polarity and measured
zeros. The profile in the measurement manifest records both units.

For a different file format, register the lab's decoder once with
`registry.register_reader("lab.binary", read_binary)` and pass
`reader="lab.binary"` to `Instrument`. The callable accepts
`source, *, profile, **limits` and returns a validated `Measurement` carrying
the scan data, diagnostics and source manifest. The instrument's profile
still describes the product. To select a previously named product explicitly,
use `meter.product("voltage")`.

## Pair the count rate with the calibrated sample flow

Inspect `registry.available_operations(rate)` to find which roles the
counter product can fill. For `particula.particle_counter.number_concentration`,
the count rate fills `rate` and the operation also requires `sample_flow`.
The first role supplies the output timestamps. If its instrument clock was
corrected, the derived product retains the originally reported timestamps
and correction intervals. Applying a second correction over an overlapping
interval raises an error. The built-in operation
joins on exact UTC timestamps, requires unique matches, and checks that both
deployments declare the same inlet and volume basis. When both instruments
declare a site, those sites must also match. For signals integrated
over different acquisition intervals, verify that their sample exposures
describe the same air. Coincident timestamps alone establish only clock
agreement.

```python
derive = counter.process(
    "particula.particle_counter.number_concentration", version="1"
)
concentration = derive.execute(rate=rate, sample_flow=flow)
print(concentration.frame.select(
    "time_utc", "number_concentration", "quality_flags", "calibration_refs"
))
```

The operation converts volumetric flow to cm³/s. At 0.60 L/min the
counter samples 10 cm³/s. A rate of 100 counts/s gives 10 cm⁻³. In the
[worked calibration change](../../studies/examples/calibrated_particle_count.py),
doubling the calibrated flow to 1.20 L/min halves the inferred concentration
to 5 cm⁻³ at the same rate.

### Choose a denominator when the flow changes

For a pooled air sample, divide all detected pulses by the total volume
sampled over the same valid intervals. Suppose the two flow settings above
each apply for one second at 100 counts/s. The first interval samples
10 cm³ and the second samples 20 cm³. Together they give 200 counts in
30 cm³, or 6.67 cm⁻³. The higher-flow interval contributes twice as much
air to that estimate.

For a time average, the intervals have equal duration, so the mean of
10 and 5 cm⁻³ is 7.5 cm⁻³. Record which quantity you are reporting.
If the flow is missing for an interval, exclude its pulses as well as
its volume from the pooled estimate and report the gap.

### Diagnose a missing concentration

Three rows of the synthetic run distinguish a measured zero from two ways
to lose the flow denominator. Use the flags and parent IDs to decide which
source record to inspect.

| Time (UTC) | Concentration (cm⁻³) | What to check |
| --- | --- | --- |
| 00:00:01 | 0 | The detector reported zero with positive flow. Include this measured value in a mean. |
| 00:00:03 | null | `nonpositive:sample_flow` identifies a matched flow reading of zero. Inspect the voltage and calibration for that reading. |
| 00:00:04 | null | `unmatched:sample_flow` identifies an absent flow timestamp. The rate parent exists and the flow parent ID is null. Compare the two instrument clocks and their recording intervals. |

For this five-row run, the three valid concentrations are 10, 0 and
10 cm⁻³. Their sample mean is about 6.67 cm⁻³. Filling both nulls with zero
would lower the mean to 4 cm⁻³ and hide the missing flow evidence. Quality
flags from both input readings travel with the result. This calculation
assumes the declared volume basis and one count per detected particle.
Corrections for coincidence and detection efficiency require instrument
evidence. For instruments with different sampling schedules, see
[Compare instruments on a common time grid](measurement-collections.md).

## Correct raw pulse rates for coincidence

Check which output you recorded. A counter can provide raw pulses and a
live-time-corrected concentration at the same time. **Never correct that
concentration a second time.** For raw pulses from
an extending (paralyzable) counter, each arrival restarts the dead time,
even when the detector misses that particle. Supply the effective pulse
time $t$ in seconds for the instrument and threshold you used.

For independent Poisson arrivals at a steady rate $\lambda$ (s⁻¹), the mean
recorded rate is $m = \lambda \exp(-\lambda t)$. The rate peaks at
$m = 1/(et)$ when $\lambda = 1/t$. Two true rates give each positive reading
below the peak. Use the correction only when independent evidence places
the counter on the rising branch ($\lambda t \leq 1$). At the peak there is
one solution. Above it the function raises `ValueError` because there is no
solution. Small reading errors near the peak can cause large errors in the
inferred rate. [Collins, Dick and Romay (2013)](https://doi.org/10.1080/02786826.2012.737049)

For example, convert a raw reading of 10,000 cm⁻³ to pulses per second
using the counted flow, correct the rate, then divide by the same flow.
The [TSI 3772/3771 manual, revision C, p. 6-3](https://wccap.wmo-gaw-wcc-aerosol-physics.org/files/cpc_3772-3771.pdf#page=71)
gives a nominal 0.35 µs pulse time for this example.

```python
from particula.instruments.coincidence import get_coincidence_corrected_rate

flow_cm3_s = 1000 / 60  # 1 L/min
raw_rate = 10_000 * flow_cm3_s
corrected_rate = get_coincidence_corrected_rate(raw_rate, pulse_time=0.35e-6)
print(f"{corrected_rate / flow_cm3_s:.2f} cm⁻³")  # 10640.35 cm⁻³
```

The increase rounds to 6.4%, as in Table 6-1. The mathematical peak does
not extend the instrument's operating range. To predict raw rates from
a simulated population, [apply the forward model to the expected count rate](../processes/ccn-retrieval.md#sample-statistical-particles).

## Apply a causal filter across input batches

The built-in voltage mean orders readings by UTC time within the signal.
`window` is a number of samples. A full window of valid samples is required.
For readings of 1, 2, 3 and 4 V and a three-sample window, the outputs are
null, null, 2 and 3 V. A file or Parquet batch boundary within that sequence
preserves the history. A gap *greater than* `max_gap_seconds` begins a new
sequence and the first two outputs there are null again.

```python
smooth = meter.process("particula.signal.voltage_mean", version="1").configure(
    window=3, max_gap_seconds=2.0
)
mean_voltage = smooth.execute(signal=voltage)
```

Apply the filter to each deployment separately. For a custom filter choose
`mode="ordered"` and declare the window and maximum-gap parameter names in
`history_parameters`. Implement the same window, minimum sample count and
reset rule in the expression. Choose `"elementwise"` for a calibration that uses
only the current sample or `"whole_record"` for a calculation that needs the
complete input. For example, subtracting the mean voltage makes every
result depend on every sample used to compute the mean. Each output then
carries the quality flags, repair status and calibration references from
the complete aligned record.

## Prescribe, save and replay the calculation

A recipe connects operations by input alias. Each step names its operation
and version, binds its roles and names its output. A later step can consume
that output along with another measured input. Here is the YAML for the
single-certificate calculation above. Save it as `inlet-number.yaml`.

```yaml
recipe_version: "1"
steps:
  - operation: lab.flow.linear
    version: "1"
    inputs: {signal: flow_voltage}
    parameters: {calibration: flow-cal-17}
    output: calibrated_flow
  - operation: particula.particle_counter.number_concentration
    version: "1"
    inputs: {rate: inlet_rate, sample_flow: calibrated_flow}
    output: inlet_number
result: inlet_number
```

JSON accepts the same mapping. In Python, `.bind(...)` names the logical
inputs and output of each step and `|` composes the steps in order.
Use the installed recipe schema to validate a candidate mapping offline.
Execution also checks each operation version, input role, field quantity,
unit conversion and parameter schema. Each input must name a supplied
measurement or an earlier output. Reusing an output alias or referring
forward to a later step fails before a dataset is published.

```python
from jsonschema import Draft202012Validator

from particula.data import describe_recipe, open_measurement, run_recipe

inputs = {"flow_voltage": voltage, "inlet_rate": rate}
pipeline = (
    calibrate.bind(signal="flow_voltage", output="calibrated_flow")
    | derive.bind(rate="inlet_rate", sample_flow="calibrated_flow",
                  output="inlet_number")
)
Draft202012Validator(describe_recipe()).validate(pipeline.describe())
from_python = pipeline.execute(inputs=inputs)
run_recipe("inlet-number.yaml", inputs=inputs, registry=registry,
           destination="inlet-number")
result = open_measurement("inlet-number")
assert from_python.frame.equals(result.frame)
print(result.manifest["lineage"]["operation"])
print(result.frame.select("scan_id", "parent_rate_scan_id",
                          "parent_sample_flow_scan_id", "calibration_refs"))
```

The manifest records the field definition, process version, parameters,
parent product identities, alignment and calibration records. Use a parent
scan ID with its parent identity when tracing an observation back to its
source. The last step writes a staged dataset and publishes it with its
recipe after the writes succeed. A failed computation leaves the product
unpublished. Reopening a saved product reads its materialized derived values and
lineage without loading the lab code. To recompute it, supply the original
input products and register the matching implementation and version.

For a custom decoder that streams normalized batches, implement the
`BatchReader` contract. Its `batches()` yields scan and diagnostic frames,
`segment` identifies the active source layout, and `manifest` is complete at
end of file. Register its constructor with
`registry.register_batch_reader("lab.binary", LabReader)`. An instrument
can select `reader="lab.binary"`; for a disk import pass
`reader_factory=registry.batch_reader("lab.binary")` to `import_to_parquet`.
Both paths create a fresh decoder for each source.

An array input contract can specify ordered `axes` and a diameter `basis`.
When an operation combines array fields, their selected axes must have the
same names, order, units and coordinate values. Spectra must also share a
diameter basis and bin geometry.
A missing channel at any depth adds `missing:<role>` to the scan, including
when the operation can compute a partial result from the remaining channels.
For a role listed in `positive_inputs`, every channel must be present and
strictly positive. A zero or negative channel adds `nonpositive:<role>`.
The process receives a null array for that scan if either check fails.

The causal voltage mean records the individual source IDs in
`parent_signal_scan_ids` for each trailing window. Quality flags, repair
status and calibration references cover every contributing sample. A window
that spans a calibration change lists both certificates. After a clock gap,
the history starts again with the current observation.

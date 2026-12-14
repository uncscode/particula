# particula.gpu.kernels._condensation_parallel

*module*

Deterministic chunk reductions for large native condensation populations.

No atomics or particle-pair storage are used. Grouping changes roundoff relative
to the serial route; representable transfer reconciliation still uses the same
four downward corrections followed by suppression of excessive uptake. All
scratch is allocated at preparation and overwritten before each use.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L1-L1)

## particula.gpu.kernels._condensation_parallel.BATCHED_MIN_SLOTS

*attribute* · *module attribute*

```python
BATCHED_MIN_SLOTS = 640
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L18-L18)

## particula.gpu.kernels._condensation_parallel.CHUNK_SIZE

*attribute* · *module attribute*

```python
CHUNK_SIZE = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L16-L16)

## particula.gpu.kernels._condensation_parallel.LEGACY_MIN_SLOTS

*attribute* · *module attribute*

```python
LEGACY_MIN_SLOTS = 4096
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L19-L19)

## particula.gpu.kernels._condensation_parallel.SINGLE_BOX_MIN_SLOTS

*attribute* · *module attribute*

```python
SINGLE_BOX_MIN_SLOTS = 512
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L17-L17)

## particula.gpu.kernels._condensation_parallel._ReductionWork

*class* · *dataclass*

```python
class _ReductionWork
```

Private scratch, retained by the prepared call and its captured graph.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L185-L192)

### particula.gpu.kernels._condensation_parallel._ReductionWork.negative

*attribute* · *instance attribute*

```python
negative: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L190-L190)

### particula.gpu.kernels._condensation_parallel._ReductionWork.partial

*attribute* · *instance attribute*

```python
partial: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L191-L191)

### particula.gpu.kernels._condensation_parallel._ReductionWork.positive

*attribute* · *instance attribute*

```python
positive: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L189-L189)

### particula.gpu.kernels._condensation_parallel._ReductionWork.status

*attribute* · *instance attribute*

```python
status: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L192-L192)

### particula.gpu.kernels._condensation_parallel._ReductionWork.__init__

*method*

```python
def __init__(positive: Any, negative: Any, partial: Any, status: Any) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L0-L0)

## particula.gpu.kernels._condensation_parallel._candidate_chunks

*function*

```python
def _candidate_chunks(candidate: Any, concentration: Any, masses: Any, mapping: Any, volume: Any, kind: wp.int32, uptake: Any, release: Any)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L31-L63)

## particula.gpu.kernels._condensation_parallel._correct_transfer

*function*

```python
def _correct_transfer(finalized: Any, masses: Any, mapping: Any, status: Any, attempt: wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L118-L141)

## particula.gpu.kernels._condensation_parallel._energy_chunks

*function*

```python
def _energy_chunks(total: Any, concentration: Any, mapping: Any, volume: Any, kind: wp.int32, partial: Any, failure: wp.array(dtype=wp.int32))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L144-L167)

## particula.gpu.kernels._condensation_parallel._finish_candidates

*function*

```python
def _finish_candidates(positive: Any, negative: Any, demand: Any, release: Any)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L66-L76)

## particula.gpu.kernels._condensation_parallel._finish_energy

*function*

```python
def _finish_energy(partial: Any, latent: Any, energy: Any, failure: wp.array(dtype=wp.int32))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L170-L182)

## particula.gpu.kernels._condensation_parallel._finish_transfer

*function*

```python
def _finish_transfer(partial: Any, gas: Any, delta: Any, status: Any)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L102-L115)

## particula.gpu.kernels._condensation_parallel._transfer_chunks

*function*

```python
def _transfer_chunks(transfer: Any, concentration: Any, mapping: Any, volume: Any, kind: wp.int32, partial: Any)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L79-L99)

## particula.gpu.kernels._condensation_parallel.candidates

*function*

```python
def candidates(p)
```

Reduce proposals into the same full-gas demand/release outputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L204-L227)

## particula.gpu.kernels._condensation_parallel.default_reduction

*function*

```python
def default_reduction(shape, device)
```

Select a cutoff using the measured single-vapor CUDA workloads.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L22-L28)

## particula.gpu.kernels._condensation_parallel.energy

*function*

```python
def energy(p)
```

Reduce accumulated transfer to extensive energy in full gas order.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L273-L295)

## particula.gpu.kernels._condensation_parallel.finalized

*function*

```python
def finalized(p)
```

Reconcile rounded uptake with a fixed capture-safe sequence.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L230-L270)

## particula.gpu.kernels._condensation_parallel.prepare

*function*

```python
def prepare(boxes, slots, gases, device)
```

Allocate O(B G ceil(N/256)) storage once, outside stepping.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_condensation_parallel.py#L195-L201)

# particula.gpu.kernels._forced_ledger

*module*

Resident particle binding and signed transfers for forced water parcels.

Packed classes follow box order, then increasing class ID. Only accepted
steps may update the ledger. Publication writes to a detached mass tensor.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_ledger.py#L1-L1)

## particula.gpu.kernels._forced_ledger._SPHERE

*attribute* · *module attribute*

```python
_SPHERE = wp.constant(F(4 * math.pi / 3))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_ledger.py#L23-L23)

## particula.gpu.kernels._forced_ledger._record

*function*

```python
def _record(sums: FloatMatrix, correction: FloatMatrix, row: int, i: int, value: F)
```

Accumulate one accepted contribution to a packed class.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_ledger.py#L71-L78)

## particula.gpu.kernels._forced_ledger.accumulate

*function*

```python
def accumulate(offsets: IntVector, counts: FloatVector, start: FloatVector, water: FloatVector, sums: FloatMatrix, correction: FloatMatrix)
```

Record heating (J) and cooling (J) in two rows.

Start and end water are kg per particle. Split the signed heat before
summing over accepted steps so reversals retain both contributions.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_ledger.py#L81-L100)

## particula.gpu.kernels._forced_ledger.check_binding

*function*

```python
def check_binding(actual: FloatVector, expected: FloatVector, status: IntVector)
```

Flag any mismatch with the validated flat float64 mirror.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_ledger.py#L26-L33)

## particula.gpu.kernels._forced_ledger.check_int_binding

*function*

```python
def check_int_binding(actual: IntVector, expected: IntVector, status: IntVector)
```

Flag any mismatch with the validated flat int32 mirror.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_ledger.py#L36-L43)

## particula.gpu.kernels._forced_ledger.finish

*function*

```python
def finish(offsets: IntVector, slot: IntVector, initial: FloatVector, counts: FloatVector, water: FloatVector, liquid_lane: int, sums: FloatMatrix, correction: FloatMatrix, masses: FloatTensor, class_gain: FloatVector, class_pos: FloatVector, class_neg: FloatVector, vapor: FloatVector, pos: FloatVector, neg: FloatVector, net: FloatVector)
```

Scatter occupied water and reduce signed transfers in class ID order.

One thread per box leaves dry cores and padding intact in the clone.
Vapor change (kg) is opposite to liquid gain. Net heat (J) includes
signed cooling. Empty groups write zero for every box total.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_ledger.py#L103-L150)

## particula.gpu.kernels._forced_ledger.pack

*function*

```python
def pack(masses: FloatTensor, population: FloatMatrix, box: IntVector, slot: IntVector, dry_lane: int, liquid_lane: int, dry_density: F, initial: FloatVector, counts: FloatVector, dry_r3: FloatVector, dry: FloatVector)
```

Gather occupied water (kg/particle), counts, and dry radii (m³, m).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_forced_ledger.py#L46-L68)

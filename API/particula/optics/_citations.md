# particula.optics._citations

*module*

Opt-in evidence for CPU optics and the bundled spectrum editions.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L1-L1)

## particula.optics._citations._GRIDS

*attribute* · *module attribute*

```python
_GRIDS = {'full': (4082, '295a1cba4055fbbd47eabe708ec147d60139a637c0d2286a78bb56cefe6a6e5f', '918a5c0b387add183c13984845e8380355e192f6586db114a9c2a01a4225e5da', 'f8aa8ad34928190864d2e441cd16e15de958e39a7e79a4b5fc0321fda921e327', '4c0ea087a7e8eb86ba790b82b699bc73b15ef829e32d5f767f3104a9eebac613'), 'reduced': (217, '923a360ddca5fec8b77754b54ec8f0061bd057994005332df91fd6208d9f07cb', '5ffee61e5936dd687f53ebff973d95080af4923921c429716c4d7b1f1aa1a384', 'ce7c69071520e7662c031c8fde2d56cc2a2274d359a43ae6e013f6b2d6ea92f9', '3bde0a0f661f33846c6d853967705ac58d3ae81bf984ce5da965474258b2f6a1')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L151-L166)

## particula.optics._citations._PROFILE

*attribute* · *module attribute*

```python
_PROFILE = ('6841226ed1902b33bbdf5c042a2c75024206d49abd134bbb49369f1eb03c9b79', 'c40322e3b2622e3afb08e0af332f6e0c97ca35bdcab259af0c3096ed44fabaa7')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L146-L149)

## particula.optics._citations._TSIS

*attribute* · *module attribute*

```python
_TSIS = ('4674476d2aacc7ae5a9c8e41b631264fb924348936bdeb4b0365e3fc2c54eaea', '4170e49cc2d451e068ef468a23924dc9a47f219734d9c4aaa6015c56a8ccf62d')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L142-L145)

## particula.optics._citations._response

*attribute* · *module attribute*

```python
_response = ContextVar('optics_response', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L82-L82)

## particula.optics._citations._matches

*function*

```python
def _matches(values, shape, digest)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L169-L176)

## particula.optics._citations.array_result

*function*

```python
def array_result(scope)
```

Credit only finite, nonempty leaf results, including named tuples.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L38-L65)

## particula.optics._citations.contributing

*function*

```python
def contributing(selected)
```

Mask intermediate spectra that will be discarded or replaced.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L130-L136)

## particula.optics._citations.contributing_particles

*function*

```python
def contributing_particles(density, index=None)
```

Require an occupied bin in a group retained by the detector.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L85-L102)

## particula.optics._citations.record

*function*

```python
def record(scope)
```

Record a contributing branch only inside a live collection.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L13-L18)

## particula.optics._citations.record_amplitudes

*function*

```python
def record_amplitudes(counts, s1, s2)
```

Exclude empty angles, skipped series and invalid amplitudes.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L68-L77)

## particula.optics._citations.record_reference

*function*

```python
def record_reference(data, grid, *, custom, pressure, absorption)
```

Identify retained fields, including band edges on a custom grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L193-L222)

## particula.optics._citations.record_sun

*function*

```python
def record_sun(nm, flux)
```

Identify the binned extension independently of its interpolation.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L179-L190)

## particula.optics._citations.staged

*function*

```python
def staged(func)
```

Roll back inner calculations if a later layer or tile fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L21-L35)

## particula.optics._citations.trial_prediction

*function*

```python
def trial_prediction(evaluate, point, seeds, response=None)
```

Cache forward evidence with its result, without accepting a trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/_citations.py#L105-L127)

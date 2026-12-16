# particula.remote._admission.parser

*module*

Validate immutable snapshots in a disposable resource-limited interpreter.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L1-L1)

## particula.remote._admission.parser._BOOT

*attribute* · *module attribute*

```python
_BOOT = '\nimport resource, sys\nresource.setrlimit(resource.RLIMIT_AS, (1536 << 20,)*2)\nresource.setrlimit(resource.RLIMIT_CPU, (8, 8))\nresource.setrlimit(resource.RLIMIT_FSIZE, (65536,)*2)\nresource.setrlimit(resource.RLIMIT_CORE, (0, 0))\nsys.path.insert(0, sys.argv[1])\nfrom particula.remote._admission.parser import _parse\nimport json\nprint(json.dumps(_parse(sys.argv[2]), allow_nan=False))\n'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L38-L48)

## particula.remote._admission.parser._HISTOGRAM_BYTES

*attribute* · *module attribute*

```python
_HISTOGRAM_BYTES = 2 * _PARENT_BYTES + _HISTORY_COPIES * LIMITS['output_bytes'] + MIB
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L33-L35)

## particula.remote._admission.parser._HISTORY_COPIES

*attribute* · *module attribute*

```python
_HISTORY_COPIES = 5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L29-L29)

## particula.remote._admission.parser._archive

*function*

```python
def _archive(data)
```

Check the writer's simple ZIP profile before the Recipes reader.

ZipExtFile can truncate decoded bytes at a declared size. Require the
actual raw stream to end there, including for forged size declarations.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L92-L155)

## particula.remote._admission.parser._bounds

*function*

```python
def _bounds(config, indices)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L168-L174)

## particula.remote._admission.parser._case

*function*

```python
def _case(data, case_id=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L206-L222)

## particula.remote._admission.parser._check_aerosol

*function*

```python
def _check_aerosol(path, data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L225-L228)

## particula.remote._admission.parser._check_process

*function*

```python
def _check_process(config)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L158-L165)

## particula.remote._admission.parser._document_check

*function*

```python
def _document_check(kind, data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L177-L203)

## particula.remote._admission.parser._parse

*function*

```python
def _parse(kind)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L231-L262)

## particula.remote._admission.parser.estimate

*function*

```python
def estimate(job, content)
```

Resolve all cases and apply aggregate service and requested budgets.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L265-L287)

## particula.remote._admission.parser.inspect_bytes

*function*

```python
def inspect_bytes(kind, data, aerosol=None)
```

Return estimates without exposing parser diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/parser.py#L51-L89)

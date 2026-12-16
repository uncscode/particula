# particula.remote._admission.contract

*module*

Closed v1 metadata shared by offline planning and command admission.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L1-L1)

## particula.remote._admission.contract.APPROVAL

*attribute* · *module attribute*

```python
APPROVAL = ('job', 'plan_sha256')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L38-L38)

## particula.remote._admission.contract.ATTEMPT

*attribute* · *module attribute*

```python
ATTEMPT = ('run_id', 'attempt')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L37-L37)

## particula.remote._admission.contract.COMMAND

*attribute* · *module attribute*

```python
COMMAND = 'particula-admission-v1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L15-L15)

## particula.remote._admission.contract.FIELDS

*attribute* · *module attribute*

```python
FIELDS = {'capabilities': (), 'operations': (), 'validate': ('job'), 'begin': (*APPROVAL, 'role'), 'chunk': ('upload_id', 'offset', 'data'), 'finish': ('upload_id'), 'artifacts': (), 'submit': (*APPROVAL, 'bindings', 'request_sha256'), 'analyze': (*APPROVAL, 'bindings', 'request_sha256'), 'lookup': ('submission_id'), 'runs': (), 'status': ATTEMPT, 'logs': (*ATTEMPT, 'limit'), 'cancel': ATTEMPT, 'outputs': ATTEMPT, 'fetch': (*ATTEMPT, 'artifact_id', 'sha256', 'offset')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L39-L56)

## particula.remote._admission.contract.KINDS

*attribute* · *module attribute*

```python
KINDS = {'recipe': 'simulation', 'sweep': 'sweep', 'analysis': 'analysis'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L57-L57)

## particula.remote._admission.contract.LIMITS

*attribute* · *module attribute*

```python
LIMITS = {'frame_bytes': 65536, 'chunk_bytes': 16384, 'document_bytes': 65536, 'aerosol_bytes': MIB, 'expanded_bytes': MIB, 'members': 12, 'upload_seconds': 600, 'artifacts': 32, 'storage_bytes': 4 * MIB, 'runs': 16, 'cases': 8, 'substeps': 10000, 'pair_steps': 100000000, 'rows': 4096, 'output_bytes': 16 * MIB, 'memory_mib': 1024, 'walltime_s': 300, 'log_bytes': 4096}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L17-L36)

## particula.remote._admission.contract.MIB

*attribute* · *module attribute*

```python
MIB = 1024 ** 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L16-L16)

## particula.remote._admission.contract.PROCESSES

*attribute* · *module attribute*

```python
PROCESSES = {'coagulation.brownian', 'condensation.isothermal'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L58-L58)

## particula.remote._admission.contract._code_identity

*function*

```python
def _code_identity()
```

Bind installed admission and recipe implementations without paths.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L143-L152)

## particula.remote._admission.contract.catalog

*function*

```python
def catalog()
```

Advertise only registered deterministic CPU operations.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L61-L71)

## particula.remote._admission.contract.declaration

*function*

```python
def declaration(spec, role)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L90-L97)

## particula.remote._admission.contract.identifier

*function*

```python
def identifier(value, width=32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L78-L83)

## particula.remote._admission.contract.integer

*function*

```python
def integer(value, maximum, minimum=1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L86-L87)

## particula.remote._admission.contract.plan

*function*

```python
def plan(endpoint, owner, job)
```

Bind content and policy independently of staging locations.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L155-L173)

## particula.remote._admission.contract.sha

*function*

```python
def sha(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L74-L75)

## particula.remote._admission.contract.sources

*function*

```python
def sources(job)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L100-L101)

## particula.remote._admission.contract.validate

*function*

```python
def validate(job)
```

Reject unknown fields and resources before allocating space.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/contract.py#L104-L140)

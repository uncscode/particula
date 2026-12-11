# particula.execution.checkpoint_extensions

*module*

Canonical registered state and versioned prepared-checkpoint validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/checkpoint_extensions.py#L1-L1)

## particula.execution.checkpoint_extensions._payload_map

*function*

```python
def _payload_map(payloads, expected)
```

Validate full inventory, primitive dtype, shape and finite bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/checkpoint_extensions.py#L99-L118)

## particula.execution.checkpoint_extensions.configurations

*function*

```python
def configurations(plans)
```

Strip live adapter implementations from checkpoint configuration.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/checkpoint_extensions.py#L20-L25)

## particula.execution.checkpoint_extensions.restore_host_fields

*function*

```python
def restore_host_fields(saved, host)
```

Rebuild validated CPU fields from authoritative bytes before upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/checkpoint_extensions.py#L121-L156)

## particula.execution.checkpoint_extensions.restore_host_rng

*function*

```python
def restore_host_rng(saved, plans)
```

Validate transfer mode and host stream identities before upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/checkpoint_extensions.py#L231-L271)

## particula.execution.checkpoint_extensions.restore_targets

*function*

```python
def restore_targets(owner)
```

Resolve existing registered arrays; restart never replaces bindings.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/checkpoint_extensions.py#L203-L228)

## particula.execution.checkpoint_extensions.save_extensions

*function*

```python
def save_extensions(owner)
```

Download registered state into immutable byte payloads after sync.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/checkpoint_extensions.py#L28-L64)

## particula.execution.checkpoint_extensions.validate_envelope

*function*

```python
def validate_envelope(saved)
```

Validate legacy, extension-aware and statistical checkpoint envelopes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/checkpoint_extensions.py#L67-L96)

## particula.execution.checkpoint_extensions.validate_extension_state

*function*

```python
def validate_extension_state(saved, plans)
```

Check declared adapter state and device clock before any upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/checkpoint_extensions.py#L159-L200)

# particula.experiments.mcp

*module*

Optional stdio tools for the local Brownian experiment.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/mcp.py#L1-L1)

## particula.experiments.mcp._DOCUMENT

*attribute* · *module attribute*

```python
_DOCUMENT = {'document': {'type': 'object'}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/mcp.py#L15-L15)

## particula.experiments.mcp._REVIEW

*attribute* · *module attribute*

```python
_REVIEW = {'handle': {'type': 'string', 'pattern': '^[a-f0-9]{32}$'}, 'plan_sha256': {'type': 'string', 'pattern': '^[a-f0-9]{64}$'}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/mcp.py#L16-L19)

## particula.experiments.mcp._TOOLS

*attribute* · *module attribute*

```python
_TOOLS = {'list_processes': ('List supported local experiment operations.', {}), 'describe_process': ('Describe a supported operation.', {'operation': {'type': 'string'}}), 'validate_experiment': ('Check one tutorial-v1 experiment without staging.', _DOCUMENT), 'plan_experiment': ('Prepare and preview one case without launching.', _DOCUMENT), 'run_experiment': ('Run the explicitly reviewed local plan once.', _REVIEW), 'inspect_results': ('Recover verified results without submitting.', _REVIEW), 'export_experiment': ('Save verified replay inputs and history within the case.', _REVIEW)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/mcp.py#L20-L43)

## particula.experiments.mcp._call

*function*

```python
def _call(name: str, arguments: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/mcp.py#L46-L70)

## particula.experiments.mcp.main

*function* · *async*

```python
async def main() -> None
```

Serve only the closed recipe operations on standard input/output.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/mcp.py#L73-L119)

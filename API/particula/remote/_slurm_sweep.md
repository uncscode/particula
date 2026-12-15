# particula.remote._slurm_sweep

*module*

Map a reviewed pilot and the remaining uniform recipe cases to Slurm.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_sweep.py#L1-L1)

## particula.remote._slurm_sweep._case

*function*

```python
def _case(root, profile, row)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_sweep.py#L118-L129)

## particula.remote._slurm_sweep._check_pilot

*function*

```python
def _check_pilot(root, plan, report)
```

Reopen the exact successful pilot, withholding stale success on error.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_sweep.py#L212-L234)

## particula.remote._slurm_sweep._preview

*function*

```python
def _preview(root, profile, job, files, staging)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_sweep.py#L21-L100)

## particula.remote._slurm_sweep._report

*function*

```python
def _report(root, plan)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_sweep.py#L132-L137)

## particula.remote._slurm_sweep._save

*function*

```python
def _save(root, profile, plan, files)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_sweep.py#L140-L159)

## particula.remote._slurm_sweep._saved

*function*

```python
def _saved(root, profile, key)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_sweep.py#L103-L115)

## particula.remote._slurm_sweep._submit_cases

*function*

```python
def _submit_cases(root, plan, plans, sources, check_inputs, report, attempt)
```

Keep verified cases and publish new acknowledgements directly.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_sweep.py#L237-L283)

## particula.remote._slurm_sweep.dispatch

*function*

```python
def dispatch(root: Path, profile: dict, op: str, args: dict) -> dict
```

Review the full matrix and verify its pilot before extending.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_sweep.py#L162-L209)

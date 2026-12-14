# particula.remote._colab_plan

*module*

Bind a private Colab session, environment and spending terms offline.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_plan.py#L1-L1)

## particula.remote._colab_plan.BOOTSTRAP

*attribute* · *module attribute*

```python
BOOTSTRAP = Path(__file__).with_name('_colab_bootstrap.py')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_plan.py#L19-L19)

## particula.remote._colab_plan.CLI_VERSION

*attribute* · *module attribute*

```python
CLI_VERSION = '0.8.1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_plan.py#L18-L18)

## particula.remote._colab_plan.TARGET

*attribute* · *module attribute*

```python
TARGET = 'colab'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_plan.py#L20-L20)

## particula.remote._colab_plan._check_extras

*function*

```python
def _check_extras(packages: dict[str, str]) -> None
```

Accept unambiguous stable releases of both required L4 packages.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_plan.py#L23-L36)

## particula.remote._colab_plan._lock

*function*

```python
def _lock(profile: dict, wheels: Path) -> int
```

Require a complete, flat wheelhouse with one version per package.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_plan.py#L39-L86)

## particula.remote._colab_plan.plan

*function*

```python
def plan(root: Path, job_path: Path, profile_path: Path, keep: bool) -> dict
```

Resolve the same science as local Compute under remote approval terms.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_plan.py#L150-L205)

## particula.remote._colab_plan.profile_terms

*function*

```python
def profile_terms(path: Path) -> dict
```

Read explicit personal terms without invoking any provider tools.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_plan.py#L89-L147)

# particula.experimental_design._template_warp

*module*

Resident grid search and prediction on independent held-out replicates.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/_template_warp.py#L1-L1)

## particula.experimental_design._template_warp._heldout

*function*

```python
def _heldout(samples: FloatMatrix, curves: FloatMatrix, scale: FloatVector, losses: FloatMatrix, settings: int, out: FloatMatrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/_template_warp.py#L27-L48)

## particula.experimental_design._template_warp._training

*function*

```python
def _training(samples: FloatMatrix, curves: FloatMatrix, scale: FloatVector, losses: FloatMatrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/_template_warp.py#L12-L24)

## particula.experimental_design._template_warp.score_bank

*function*

```python
def score_bank(train, test, bank, sd, device, batch_size)
```

Upload templates once and return per-campaign held-out scores.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/_template_warp.py#L51-L83)

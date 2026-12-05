# particula.experimental_design.template_bank

*module*

Bounded nuisance-grid refits for large sets of simulated experiments.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/template_bank.py#L1-L1)

## particula.experimental_design.template_bank.score_template_bank

*function*

```python
def score_template_bank(training, held_out, templates, *, scale, device='numpy', batch_size=256)
```

Select a nuisance setting on training data and score a fresh replicate.

training and held_out have axes (campaign, exposure, channel). templates
has axes (candidate, nuisance setting, exposure, channel); each entry is
an expected signal in physical units. scale gives one positive standard
deviation per channel. This loss assumes independent Gaussian errors
after conditioning on the nuisance setting and complete measurements.
Use a covariance-aware likelihood for correlated or masked measurements.
Each candidate independently selects its minimum training loss. Exact
ties select the first supplied setting. Return held-out half squared
standardized residual sums with axes (campaign, candidate).

Device 'numpy' supplies the reference. 'cpu' or 'cuda:0' selects native
Warp. The Warp implementation uploads the template bank once and batches
independent campaign pairs, downloading only the held-out losses.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/template_bank.py#L6-L73)

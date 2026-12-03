# Replot the sulfonate study

From a repository checkout with Particula, Matplotlib, NumPy, pandas and Pillow installed, run:

```sh
python studies/xiong-coated-salt/plots/replot.py
```

This writes the five figures and the square vector graphical abstract into `docs/images/xiong-coated-salt/`. The plots read nine CSV members directly from [plot-data.zip](../../../website/public/study-data/xiong-coated-salt/plot-data.zip). Each row stores a plotted observation, a prediction or coordinates for a sensitivity bar. To rebuild only the collection artwork, run `python -m scripts.render_literature_tocs xiong-coated-salt`.

| Figure | Archive members | Meaning |
|---|---|---|
| 1. C7 correction transferred to C2 | activation, transfer | Match salt host, carbon number and organic dry volume. Subtract the observed mean from each prediction and divide by the authors’ standard deviation. The primary fit uses one C7 mixture and the joint fit uses six. |
| 2 and TOC. Activation across chains | activation, chain_fit | Author-reported κ and additive values for each host and coating, plus the phase-calibrated predictions for 70%-organic sulfate. Chain contrasts compare the published means within each matched mixture. |
| 3. Visible separation on drying | separation, direction | Published microscope assignments and relative humidity in percent. Blank cells denote no observed separation. The calculated two-liquid free-energy advantage is given in units of RT per dry formula mole. |
| 4. Pure wet surface and mixed aerosol | surface, activation | Pure-compound tension, its reported spread and the buffered Gibbs model floor in mN/m. The last two columns give the C7/C8 mixed-particle κ predicted by the cooperative and Gibbs surface models. |
| 5. Cloud impact | cloud_count, cloud_growth, cloud_optics | Simulated activated number in cm⁻³ at three dry coating fractions, effective radius in µm during ascent, and the C8 minus C7 difference in 550 nm optical depth by coated number fraction and size-bin resolution. The zero-coating contrast is identically zero. |

The original activation study and the authors’ workbook supply the activation inputs. Drying measurements use the chemical identities in the published microscopy figure, which interchanges the two C8 worksheet labels. The [reproducibility page](../../../docs/studies/literature/xiong-coated-salt/reproducibility.md) traces the input measurements, fits, forward calculations and parcel simulations. [Activation paper](https://doi.org/10.1029/2024JD041920) · [Activation data](https://doi.org/10.5281/zenodo.13922548) · [Microscopy Figure 6](https://acp.copernicus.org/articles/23/8979/2023/)

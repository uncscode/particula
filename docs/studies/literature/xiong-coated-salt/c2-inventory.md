# What C2 reveals about salt access and dry particle size

The two-carbon sulfonate provided two different tests. In the first, its measured cloud activation was excluded while an interaction was fitted to the seven-carbon sulfonate. In the second, both chains entered calibration and the question became whether the model could predict a withheld organic fraction or a pure particle. The two tests answer different physical questions. [Study overview and Figure 1](index.md) · [Xiong et al. workbook](https://doi.org/10.5281/zenodo.13922548)

## Freezing a C7 interaction

We represented each sulfonate as a sodium counterion and an organic ion built from a methanesulfonate group plus one methylene group for C2 or six for C7. The two directional water–alkyl interaction energies changed together, preserving their ratio. At the four source diameters, we calculated the maximum equilibrium supersaturation, converted each to apparent κ using water surface tension and averaged the four values with equal weights. The modeled comparison used 298.15 K, 72 mN/m and initially the full nominal salt and organic inventories. The reported measurements provide a single mean and descriptive standard deviation for each mixture. [Experimental method and composition convention](https://doi.org/10.1029/2024JD041920)

Multiplying the water–alkyl interaction by 2.73 fitted the four-size C7 mean at 70% organic dry volume on ammonium sulfate. Its smaller effect on C2 was consistent with the smaller number of alkyl groups in the representation. Across six C2 mixtures on sulfate and NaCl, the mean absolute κ error rose from 0.0681 to 0.0700. Fitting C2 alone drove the nonnegative interaction to zero. That gave an error of 0.0677 versus 0.0650 for the authors’ additive reference. At 25% organic dry volume on sodium chloride (NaCl), the independent full-data fits still predicted too much activation for both chains. They gave κ of 1.036 for C2 and 1.004 for C7 against 0.85 ± 0.10 and 0.72 ± 0.10 measured.

At 70% organic volume on ammonium sulfate, fitting C7 slightly increases the C2 error. In the [figure tables (ZIP)](../../../../website/public/study-data/xiong-coated-salt/plot-data.zip), select ammonium sulfate (`host = AS`) and 70% organic volume in both files. In `activation.csv`, use `v = 0.7` and numeric chain 2. In `transfer.csv`, use `ovf = 0.7` and chain `C2`.

| C2 prediction | Predicted κ | Prediction minus the measured mean of 0.46 |
| --- | ---: | ---: |
| Original interaction (`original`) | 0.4193 | −0.0407 |
| Interaction fitted to one C7 mixture (`primary`) | 0.4161 | −0.0439 |

Dividing −0.0439 by the reported spread of 0.05 gives the residual of about −0.88 plotted in Figure 1. This is a scale for comparing mixtures. The spread across sizes does not give the uncertainty of the mean.

## Two explanations for the same missing water uptake

A common change in the modeled salt contribution or dry volume described the mixtures better. Each fit allowed a separate effective organic inventory for C2 and C7. The first assigned 77.85% of the host salt to the active solution. The second kept the entire salt inventory at the smaller dry volume implied by a diameter 92.02% of nominal. Withholding one coating fraction at a time gave the same mean absolute κ error of 0.022. On the nominally 100 nm sulfate particle at 70% organics the two fits imply total sulfate masses differing by 0.061 fg per particle. A composition-resolved dry mass at that size would distinguish those inventories.

The inferred C2 organic inventory was 1.33 times nominal. Density or dry-size error can change that fitted factor even if every molecule dissolves. At the pure end of the series the fitted model predicts κ from 0.442 to 0.455 across sizes, above the reported pure-C2 mean of 0.37 ± 0.03. The source does not identify the size weighting for that endpoint. [Xiong et al., pure compounds and mixtures](https://doi.org/10.1029/2024JD041920)

## What the reported spread says about 40 nm

There is no individual 40 nm activation value in the sulfate mixture row. Two constructed trends across 40, 60, 80 and 100 nm reproduce its mean and standard deviation of 0.46 ± 0.05 exactly. One gives κ of 0.396 at 40 nm and the other gives 0.524. Size-resolved output from the activity model is therefore a prediction. In the cloud calculation the dry activation cutoff falls within this size range, so carrying a mean to every diameter is an explicit sensitivity choice. [Cloud response](cloud-response.md) · [Data, simulation source and reproduction](reproducibility.md)

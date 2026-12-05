# Reproducing the paired cirrus calculations

The CPU plotting example reads the packaged coordinates and redraws the published two-panel figure. The plot and graphical abstract redraw offline. For the longer replay, the prepare command needs Internet access to retrieve the versioned Wagner chamber dataset, the DLR LaMP flight archive and the Warren–Brandt ice optical constants. It checks their SHA-256 fingerprints and extracts the inputs into the chosen work directory. Digitized particle sizes and transcribed flight-leg measurements accompany the saved plot coordinates. It regenerates simulations in a separate directory. Keep the cloud ensemble and its time-step refinements together when comparing counts.

In the checkout, use Python 3.12+ with the Particula development environment, NumPy, SciPy, pandas, Matplotlib and Warp 1.11.1. Set `PYTHONPATH` to the absolute repository root to select the local Particula source. The main physical study used revision `3fb8d2e0f17d3f6536106c98b86952dc94f003c2`. The experimental-design calculations used `7db2685b9603a510a13918078fe603a75f3179b3`. The latter supports both interfaces. The published GPU study used a GeForce RTX 5060 with 8 GiB. During the revision, eight prior cloud pairs reproduced to within 4.5 × 10⁻¹⁶ percentage points on the newer checkout.

Run the following commands from the repository root. Choose an empty workspace for the first command. The source-and-data download has the same scripts in `replay/` and the input ZIP at its top level. With compatible Particula installed, substitute `replay/replay.py` and `figure-data.zip` for the corresponding paths in this example.

```sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1
runner=studies/wagner-cirrus/replay.py
scratch=/tmp/wagner-cirrus-reproduction
python "$runner" prepare "$scratch" --data website/public/study-data/wagner-cirrus/figure-data.zip
python "$runner" reference "$scratch"
python "$runner" aircraft "$scratch"
python "$runner" cloud "$scratch"
python "$runner" ensemble "$scratch"
python "$runner" power "$scratch"
```

| Stage | Equipment and result |
|---|---|
| reference | CPU. Repeats the 228 K scan comparisons, uncertainty bounds, exposure fits and counter reconstruction. |
| aircraft | CPU. Uses the matched 1 Hz data, both hemispheres and the 15 flight dates. Recomputes the independent-extinction comparison, clustered sensitivity and date-level power. |
| cloud | CUDA for the ascent, inherited ice and matched-cloud spectra. CPU for the independent water, optics and pulse integrations. Produces the nominal time series, size and water budgets, radiative sensitivity and crossover brackets. |
| ensemble | CUDA for threshold simulations under uncertain cloud and chamber conditions. CPU for the spectral lookup and alternative freezing laws. Repeats the confirmation and refinement runs. |
| power | CPU. Uses pulse outputs from cloud and spectral and freezing-law outputs from ensemble. Generates instrument error, recalibration, power and path-length sensitivity results. |

Use `toc.py --data <figure-data.zip> --output <output.svg>` with Python for the graphical abstract. To repeat the aerosol-size digitization, run `extract_size.py <paper.pdf> <size.csv>` with Poppler's pdftocairo available. For provenance, measurement selection and data credit, see the study's data page.

# Charged aerosols and ensembles

How much can a collision history change when the starting aerosol stays
the same? The [stochastic ensemble](gpu_prepared_stochastic.py) repeats
each box with 16 random seeds. Read the shaded bands as the spread across
runs for a single box. Comparing different boxes also changes temperature,
pressure and volume.

To ask whether ions help a particle grow before a background particle
captures it, follow [The lucky few](gpu_lucky_few.py). Each of 8,192 boxes
starts with one seed 3 nm in diameter. Count how many reach 50 nm
before capture and divide by the original number of seeds. The
[comparison with the no-ion control](../../../validation/coagulation/charged-aerosols/index.md#completed-corrected-model-publication)
shows how much uncertainty remains in the difference.

Both studies require CUDA for a new simulation. Download the ZIP for the
shared helpers or use the saved figures to compare the outcomes.

<!-- STUDY_LIST_START -->
- [Separate stochastic coagulation from initial-state variability](gpu_prepared_stochastic.py)
- [The lucky few: growth, charging and background capture](gpu_lucky_few.py)
<!-- STUDY_LIST_END -->

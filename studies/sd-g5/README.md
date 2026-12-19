# Individual-pair event clock

This standalone CPU reference finds one event for prescribed kernels. It
does not evolve particles, model growth or validate wet collision physics.

For each distinct individual pair `i < j`, supply a deterministic
`kernel(t, i, j)` in m³/s at absolute time `t` in seconds. The clock integrates
`dH/dt = sum(K_ij(t) / volume_m3)` in s⁻¹ from zero until the dimensionless
hazard reaches a positive unit-exponential draw. It then uses an independent
uniform draw in [0, 1) to choose among the instantaneous rates in lexicographic
pair order.

Run this example in the study directory. With a total rate of `1 + 2t`,
the clock reaches the supplied threshold at 1 s.

```python
from event_clock import advance

stop = advance(
    lambda t, i, j: 1 + 2 * t, members=2, volume_m3=1.0,
    start_s=0.0, end_s=3.0, threshold=2.0, uniform=0.5,
)
print(stop)
```

If `stop.pair is None`, resume at `stop.time_s` with `stop.remaining` as the
threshold and the same uniform draw. Otherwise apply the event once, including
at the observation endpoint, and use fresh draws and updated members for the
next call.

The solver locates the event in elapsed seconds so that a short wait at a
large start time retains precision. Kernel calls and the returned time use
absolute seconds. If the event rounds back to the start time, the clock
raises an error because the caller could not advance.

Use small systems with smooth, resolved rates. Split at discontinuities.
Adaptive steps can miss narrow peaks. SciPy RK45 uses `rtol=1e-13` and
`atol=1e-15 * min(1, threshold)`. A relative hazard difference up to `1e-13`
at the observation counts as a tie. These solver tolerances control local
error. Check endpoint classification against analytic solutions or further
refinement for each new rate law.

When an observation leaves a tiny residual, the next event can occur
within picoseconds. The hazard check allows `1e-10 * threshold` plus the
instantaneous total rate times `4 * eps * (1 + elapsed_s)` seconds. This
converts the event solver's absolute and relative time tolerances to
hazard units using binary64 machine epsilon. It does not bound time error
near zero rate. A zero total at selection or a positive rate lost in the
running sum raises an error.

Run the fixtures explicitly from the repository root with the development
dependencies. Default pytest and Ruff discovery omit this study.

```sh
python -m pytest -q -Werror --no-cov studies/sd-g5/event_clock_test.py
ruff check --no-fix studies/sd-g5/*.py
ruff format --check studies/sd-g5/*.py
```

To check sensitivity, replace `kernel(time_s, i, j)` in the rate calculation
with `kernel(start_s, i, j)` in a disposable copy. The linear arrival test
then gets 2 s and the 0.75 ticket selects the wrong pair.

# Storm-relative squall-line forcing

The KiD-A storm section spans 240 km east to west and 12 km vertically.
A sheared background wind carries air past a deep convective core and
stratiform region. The GATE sounding supplies the initialized temperature,
pressure, vapor and reference density. The steady solution uses the
`set_squall` routine and parameters at revision `dcaf19a5`.
[Pinned case namelist](https://github.com/Adehill/KiD-A/blob/dcaf19a592942e7858c6f47fdba3591590e2c532/namelists/SQUALL_2D.nml) ·
[Particle-release example](../../studies/examples/thermodynamics/prescribed-clouds/kid_squall_line.py)

[Return to the change of air after a line of storms in §II.2.4](air-mass-histories.md#theory-7.4.3-p13).

## Convective and stratiform branches

The horizontal factor in each branch is a sine clipped at its first
extrema. Its derivative is a cosine bell that confines vertical flow to
each branch. The convective core sits at $x=40$ km, with half-width
10 km and top at 11 km. The stratiform region sits at $x=120$ km,
with half-width 40 km. Its lower branch descends from 0.5 to 4.5 km
and the upper branch rises from 4.5 to 8.5 km. Each of these two vertical
envelopes is a squared half sine, with respective coefficients −1.3 and
+1.5 in the source. The background mass streamfunction adds
$-4z-0.5(10^{-4})z^2$ in SI units.

For the convective term the routine multiplies by density, normalizes to the
maximum over its 48 original source levels, and multiplies by density again.
Its corner density is one 250 m level higher than the primitive coordinate.
These details affect the convective amplitude and horizontal return flow.
At the center of the convective core at 5.5 km the diagnosed vertical wind
is 9.06 m/s. The stratiform center gives −1.27 m/s at 2.5 km and +1.46 m/s
at 6.5 km. The independent regression samples come from the compiled
original Fortran routine.
[Storm circulation and GATE initialization](https://github.com/Adehill/KiD-A/blob/dcaf19a592942e7858c6f47fdba3591590e2c532/src/test_cases_2d.f90)

## From air velocity to particle motion

For the [coarse releases](../../studies/examples/thermodynamics/prescribed-clouds/kid_squall_line.py),
subtract the prescribed 1 m/s settling speed from the upward wind.
A particle descends even in rising air wherever the updraft is weaker
than 1 m/s.

| Point in the storm (east, height) | Air velocity upward (m/s) | Particle velocity upward (m/s) |
| --- | ---: | ---: |
| Convective core (40 km, 5.5 km) | 9.06 | 8.06 |
| Lower stratiform branch (120 km, 2.5 km) | −1.27 | −2.27 |
| Upper stratiform branch (120 km, 6.5 km) | 1.46 | 0.46 |

These are local speeds. The core release starts at 1.5 km and drifts
horizontally as it climbs. To find its height after 20 minutes, follow
the path through the changing winds. Multiplying the core speed at
5.5 km by the full duration would assume the particle stayed in that wind.

## Open aerosol budgets

Prescribe the incoming material as kg per kg of dry reference air and each
particle bin as count per kg of dry reference air. Multiply these quantities
by the inward dry-air transfer to obtain extensive additions. The outgoing
mass uses the local donor inventory divided by its cell's integrated dry-air
mass. The material balance over a sample interval is initial plus imported
equals airborne plus deposited plus exported. Deposition here uses resolved
particle settling. The published run's precipitation and phase changes
require additional microphysics.

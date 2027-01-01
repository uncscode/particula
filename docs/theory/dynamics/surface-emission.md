# Wind-driven emission from a finite dust bed

How much dust a gust carries depends on how far and for how long the wind exceeds the erosion threshold, and on how much erodible material remains. In the two-gust dune experiment, a second gust of equal strength lifts fewer fine grains because the first exhausts that class. The source transfers dry particulate mass in kilograms between a finite surface patch and the airborne population. [Two-gust example](../../studies/examples/particle-processes/gust_dust_emission.py)

## From wind at a reference height to vertical mass flux

Sample the east and north components of the horizontal air velocity, $u$ and $v$ in m/s, at a declared physical height above the local bed. The dimensionless drag coefficient $C_D$ links this reference wind to a friction velocity $u_*$ and hence to the magnitude of surface shear stress $\tau$ for air density $\rho_a$.

$$
u_* = \sqrt{C_D}\sqrt{u^2+v^2}, \qquad |\tau| = \rho_a u_*^2 .
$$

The user supplies an onset threshold $u_{*t,i}>0$ in m/s and a vertical emission coefficient $E_i$ in kg m⁻² s⁻¹ for each emitted class $i$. This example uses the illustrative law

$$
F_i = E_i \max\!\left(\frac{u_*^2}{u_{*t,i}^2}-1,\,0\right).
$$

$F_i$ is airborne dry mass emitted per unit erodible surface area and time. A threshold can depend on the size of surface grains, their cohesion and gravity. The Shao–Lu analysis treats loosely arranged spherical grains on a dry, bare surface. Saltating parent grains and the aerosols they liberate can have different diameters. Here the input classes specify the *emitted* aerosol, with an independently prescribed threshold and flux coefficient. Applying the law to field conditions requires size-resolved flux and surface observations. [Shao and Lu (2000)](https://doi.org/10.1029/2000JD900304)

By default each class responds to the current wind alone. You can also make release depend on whether sand is already hopping. In either case you supply the thresholds and bed masses. The model has no soil moisture or crust law. [Section 12.1](wind-erosion.md#theory-12.1.1-p7) shows how a lower stopping threshold, gusts, crusts and water change the outcome. Over flat, bare ground in neutral air, a roughness length $z_0$ gives the drag coefficient for a wind measured at height $z$ as $C_D=[0.4/\ln(z/z_0)]^2$.

<a id="theory-dust-from-sand"></a>
### Dust from hopping sand

[Section 12.2](dust-emission.md#theory-12.2.2-p1) counts dust as a share $\alpha$, in m⁻¹, of the sand that hops along the ground. For the sand of [section 12.1](wind-erosion.md#theory-12.1.1-eq3), the law above gives that release while sand moves, if you set

$$
u_{*t}=u_{*\text{stop}}=0.289\ \text{m s}^{-1},\qquad E=\alpha\,C\,\frac{u_{*\text{stop}}}{g}\,\tau_\text{stop}=\alpha\times0.018\ \text{kg m}^{-1}\,\text{s}^{-1}.
$$

Here $C=6.1$ is the flux constant of [section 12.1](wind-erosion.md#theory-12.1.1-eq3), not the drag coefficient, and the air density is 1.2 kg m⁻³. With these rounded numbers the release agrees within 1%.

With several sizes, give each class its share of the emitted mass as part of $E$. Set the bed mass to the dust that impacts can free, not to all the soil. This calculation assumes a continuing supply of loose sand. Only the dust inventory can run out.

At 2 m above the example bed, an 8 m/s wind can keep sand hopping but cannot start it. Did a gust set the sand moving first? To let that history decide the release, supply **two friction velocities for the sand** in m/s. Set every `DustClass.threshold` to the same stop value and set `BedPatch.start_threshold` to the start value. For the example stresses and air density these are $\sqrt{0.100/1.2}$ and $\sqrt{0.150/1.2}$ m/s respectively. They are illustrative inputs. [Martin and Kok (2018)](https://doi.org/10.1029/2017JF004416) discuss evidence for distinct thresholds in the field.

Each patch begins at rest unless you set `initially_moving=True`. At or above the start, sand moves. At or below the stop it rests. Between them it keeps its last state. All classes on the patch emit only while the same sand moves, using the stop in the flux equation above. One class can run out while the others continue. Equal thresholds give the original flux with zero release at equality. Omitting the start keeps the original independent class thresholds.

<a id="theory-gust-integration"></a>
## Integrating a gust and depleting the bed

For patch $p$ with erodible slope area $A_p$ in m² and available bed mass $B_{pi}$ in kg, the accepted mass during an interval is

$$
\Delta M_{pi} = \min\!\left[B_{pi},\ A_p\int_{t_0}^{t_1} F_i(t)\,dt\right],
\qquad B'_{pi} = B_{pi} - \Delta M_{pi}.
$$

Use the physical area covered by erodible material, including the represented crosswind thickness of a 2-D slice. Each patch samples its local wind at the horizontal center of its bottom cell. With componentwise linear wind between sounding records, $u^2+v^2$ is quadratic in time. The integral splits at sounding times and at threshold crossings. A reversing wind can reach the stop and then the start within one output interval. Even touching the stop brings moving sand to rest. Supplying a different wind at each minute mark gives linear ramps between those samples. A minute held at constant wind needs the same wind at both ends.

The calculation integrates the flux before advancing the interval. Both airborne representations inject its integral at the left endpoint, an operator-splitting approximation for the positions and fates of newly emitted material. Refine accepted intervals to resolve the emission timing relative to deposition and boundary crossings. The offline source precomputes the schedule on the recorded grid. Resolved mode reserves one weighted slot for each nonzero patch–class–interval combination before any mass moves. The checkpoint records the accepted interval, stable record IDs, remaining patch masses and, when enabled, patch motion. Restore checks the saved motion against the precomputed schedule at that boundary before advancing.

Several short withdrawals can leave the displayed bed mass unchanged even
when their sum would change it. `SurfaceEmission` keeps the computed debits
for each patch and class without rounding the balance after each subtraction.
Zero stock, coefficient or excess gives zero release. If the mass product
overflows or underflows, the calculation retries with the exact binary
factors before applying the stock limit.

At each interval boundary it rounds the balance to a multiple of the smallest
positive float64 mass ($2^{-1074}$ kg), keeping a tie on the bed. The difference
between successive balances funds the release. For example, two half-unit
requests together fund one unit in the second interval. The stored release
and remaining mass each have float64 precision.

For each patch and class, the surface budget adds the stored releases
as integer multiples of $2^{-1074}$ kg. The schedule stores one rounded
float64 total per boundary. A small release can leave that total unchanged
but cannot decrease it. Appending a frame leaves earlier totals unchanged.

Near the largest finite float64 mass, only the release
that empties a bed can be limited to the unissued stock and the amount
that can still be added. If sequential rounding leaves less room than the
unissued stock, the shortfall must fit both of these bounds.

- Half a float64 spacing of the initial stock per preceding frame.
- $10^{-14}$ times the closing release.

This can leave a rounding residual in the delivered total even with an
empty physical bed. For example, nine equal time steps covering 0.7 s at
a constant rate of $3 \times 2^{1023}$ kg/s exhaust the largest finite
float64 stock. The accurately summed releases fall one spacing short.

An overflowing intermediate sum is retried with exact binary values.
If a single resolved material still overflows after conversion to grain
count and back, the schedule can try the adjacent smaller closing release.
That adjustment requires both the emitted and delivered totals to round to
the initial stock. Construction raises `ValueError` if the correction would
erase a release, change an earlier interval, or fail the applicable bounds.

<a id="theory-dust-bed-budget"></a>
## Closing the dry-material budget

For a spherical emitted grain of diameter $d_i$ and density $\rho_i$, its dry mass is $m_i=\pi\rho_i d_i^3/6$. A release represents $\Delta N_{pi}=\Delta M_{pi}/m_i$ grains. Fractional weights are meaningful here. If material $s$ contributes fraction $f_{is}$ of the grain mass, its released inventory is $\Delta M_{pi} f_{is}$.

In binned mode the bottom cell receives represented count and dry mass by material. The prescribed field flow then transports those inventories. In resolved mode the same dry mass funds a weighted record at a specified physical height above the bed, with a prescribed downward slip speed. Its subsequent fate can be airborne, deposited or escaped. Deposited grains remain in a separate reservoir. With no other sources, local mass exchange or imports, initial dry bed kg of each class equal current bed, airborne, deposited and exported kg summed together. [Fixed-grid and parcel guide](../../guide/processes/parcels.md)

In both modes, the bed budget uses the current patch balances. Future
surface records already draw on those balances. Adding their pending mass
to the separately rounded final balance could overflow even at the initial
boundary. Manual reservations remain separate.

A manual record reserves its material until its launch interval starts.
Initially airborne records draw nothing from the bed. With no declared
manual stock, the pending manual records fund the whole independent bed.
With declared stock, the bed also includes the unreserved remainder.

When the combined bed mass reaches $2^{1023}$ kg, rounding a subtotal
before splitting or adding it can change the result with patch order.
At construction the run bounds the total using the number of terms,
the largest inputs and the largest material fraction. A fraction can
slightly exceed one within the normalization tolerance. This conservative
bound can select exact sums below the threshold too.
The run retains the unrounded manual remainder and sums pending
manual material, patch balances and material products before rounding
each bed material once. A reservation that rounds to the declared stock
leaves no free mass if its exact value is slightly higher.

In this range, runs with manual records also sum pending count, charge
and material mass exactly across manual and surface records. If a pending
value is nonfinite or converting a total to float64 overflows,
`GridRun.budget()` raises `FloatingPointError` even when the bed mass fits.

For these runs the checkpoint identity includes the unrounded remainder.
An implicit bed and a declared bed that exactly funds the same records
both have zero remainder and can restore each other's checkpoints.
Checkpoints store the remainder plus all pending slots as a rounded
material total, separately from the patch balances. If a reservation
or bed material overflows float64 on final conversion, the run raises
`FloatingPointError`. Even with a finite bed budget, the converted
particle payloads can sum to too much mass to checkpoint.

At the lower float64 limit, splitting a release between materials can lose
a positive share. For example, two patches can each supply one minimum mass
unit of a 50/50 mixture in the same interval. A shared bin receives one unit
of each material because the calculation combines the class mass in that
cell before splitting it. Separate resolved slots cannot each hold half
a unit per material. The schedule rejects such a partition before reserving
records. Checking trace amounts separately for each resolved patch and
frame can increase schedule construction time.

For example, a 30/70 split of 2,024 minimum units gives 607 and 1,417
units. Both shares round to the nearest available amount and their sum
closes exactly. When a share misses the usual relative tolerance of
$10^{-14}$, it must round to its nearest amount. The shares must still
sum to the release within that relative tolerance, with exact closure
for subnormal releases.

At each frame boundary, the accumulated error of these coarse shares
must stay within half a minimum unit per material and class. This limit
applies both to the class total and locally to each binned cell or
resolved patch.

Binned mode first checks the direct patch contributions together in
each cell and class. If they pass, it keeps them separate. If they fail,
it pools all releases for that cell and class in the current frame and
retries the split. Each pooled share is checked against the exact sum
of the original patch releases multiplied by its material fraction.
Rounding the cell mass first can hide a small excess over the limit.

After these local choices, the schedule checks the accumulated error for
the class across all cells. If the error exceeds the limit, construction
fails without retrying cells that passed locally, even when pooling one
of those cells would bring the class within the limit.

The local limit also matters when errors cancel across cells. For example,
30% of four units rounds down to one and 30% of six rounds up to two.
If different cells repeat these releases, their opposite errors cancel
in the total but exceed the local limit by the third frame. The schedule
rejects that sequence before delivery.

Conversion checks apply only to positive releases. All reserved resolved
counts must fit together across patches and classes. Binned counts in a
cell and class must fit until the first opportunity for outward transport.
A periodic face returning to the same cell frees no capacity. The grid
checks the transported fields.

Rebuild schedules from the original forcing after changing the accounting
method. Even ordinary withdrawals can change the last bits of a balance and
invalidate a checkpoint. If the identities differ, replay from the start.

Return to [the three soils in V.2.2](dust-emission.md#theory-12.2.2-p26). That calculation assumes the sand never runs out. What changes if the field [runs out of loose sand before it runs out of dust](dust-emission.md#theory-12.2.2-p6)?

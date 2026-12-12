# Chamber wall loss

<a id="wall-loss-distinguish-removal-redistribution-and-geometry"></a>

A chamber spectrum can change because particles deposit on walls, merge, grow,
or leave with the airflow. Start with a single mechanism and an interpretable
budget before fitting a combined model to measurements.

## Read a size-bin decay against a dilution reference

Suppose the measured clean-air flow, chamber volume and elapsed time predict that 80% of the initial particles remain after a flush. Under well-mixed, fixed-volume conditions, [dilution alone](../sources-and-dilution/cpu_dilution.py) gives that same surviving fraction in every occupied size bin. Compare each bin’s final number concentration with its own initial value over the same interval.

If one bin retains 60%, its measured concentration is 0.60 / 0.80 = 0.75 of the dilution-only prediction. With independent first-order dilution and wall loss, fixed particle sizes and no other sources or sinks, this gives a wall survival fraction of 75% for that bin. If particles can grow or merge, they also cross bin boundaries. Use the [combined chamber example](chamber_forward_simulation.py) to examine those rate contributions before attributing the shortfall to deposition.

Choose the [spherical](spherical_wall_loss_strategy.py) or [rectangular](rectangular_wall_loss_strategy.py) example to compare the inferred survival with a chamber model. Match elapsed time, initial size distribution and wall-mixing assumptions when comparing geometries.

## Separate electric drift from mixing

A size bin can have zero mean charge while containing many charged particles.
[Check opposite charges in a box, sphere and cylinder](wall_loss_builders_factory.py),
then [fit early chamber counts](coupled_wall_fit.py) and compare the later
size bins. A close match to total number can hide errors of opposite signs
in different bins.

Use [direct Warp wall loss](../../../../guide/gpu/direct/dilution-and-wall-loss.md#direct-gpu-wall-loss)
for resolved particles in device arrays. For a resolved or statistical aerosol,
[prepare the wall process](../../../../guide/processes/wall-loss.md#choosing-a-strategy-and-backend)
for Warp CPU or CUDA. The discrete and radius-PDF examples use native CPU.

<!-- STUDY_LIST_START -->
- [Can stronger mixing explain the loss of charged particles?](coupled_wall_fit.py)
- [Compare chamber geometry and competing particle processes](wall_loss_tutorial.py)
- [Configure chamber loss without a unit mismatch](wall_loss_builders_factory.py)
- [Explain a chamber spectrum using separate rate contributions](chamber_forward_simulation.py)
- [Separate size-selective removal from particle growth](spherical_wall_loss_strategy.py)
- [Track removal in a rectangular chamber](rectangular_wall_loss_strategy.py)
<!-- STUDY_LIST_END -->

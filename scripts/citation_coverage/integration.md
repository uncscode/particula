# Numerical integration coverage

The review for [#2117](https://github.com/uncscode/particula/issues/2117)
screened the 110 non-test Python modules under `particula/execution/` at
`b064941`, including the three adapter modules. The groups below separate
the accepted CPU methods from other schedules, numerical work and replay.
Names omit the `.py` extension. Only the five
[`integration-*.json` records](records/) provide symbol and call reviews.
Run `python -m scripts.citation_inventory --check` to check those records.

## Accepted CPU work

- `ode` owns the RK23, ROS2 and ROS3 updates. Construction, trial callbacks,
  rejected steps and equal bounds provide no independent observations.
  `condensation_ode` delegates accepted steps to this controller.
  `cpu_restart` reconstructs state and controls. Only new accepted steps count.
- `splitting` composes deterministic flows. A group needs at least two
  children and advancing component clocks that reach their intended endpoints.
  A later failure discards the cycle. `split_restart` restores the tree
  without advancing it. `forcing` limits the interval at environment knots.
- Outside this directory, `recipes/analysis` computes weighted radius
  histograms. Reading a parent, combining saved results or checking a
  histogram in `remote/_evidence` supplies no new solver evidence.

## Remaining numerical work

- `_condensation_cpu_ros3` and `_condensation_jacobian` support the analytic
  and finite-difference CPU linearizations.
  The KPP coefficient source does not cover these choices. Original theory
  references for these precise ROS-2 and ROS-3 variants remain unverified.
- `cpu_simulation` applies native processes in order. `statistical_coupling`
  resets particle clocks between operators and can follow them with ion
  kinetics and exchange. Neither schedule establishes the deterministic
  flow assumptions used here. `_statistical_session`, `statistical_endpoints`
  and fixed-step process adapters have separate state and acceptance rules.
  On download, `statistical_endpoints._restore_box` uses count-weighted
  wet masses to place incoming subgroups. This reconstruction supplies
  no new evidence of an integration step or particle transfer.
- `gpu_condensation_ode` has host-controlled RK23 and scalar or block ROS3.
  `gpu_resident_condensation` uses device control. `gpu_coupled` can order
  events before or after growth. `gpu_restart` restores state. No device
  acceptance hook is enrolled. The coefficient audit in
  [integration-device.json](records/integration-device.json) covers
  `_ros3_coefficients`. Its consumers and supporting modules include
  `_gpu_condensation_ros3`, `_gpu_condensation_block_ros3`,
  `_condensation_ros3_kernels`, `_condensation_block_kernels`,
  `_condensation_ode_kernels`, `_condensation_ode_opt`,
  `_condensation_device_control`, `_condensation_reservoirs`,
  `_adaptive_condensation_plan`,
  `_adaptive_condensation_physics` and `_bat_table`.
- `multivapor_parcel` and `_multivapor_parcel_kernels` implement independent
  parcel stepping. Outside this directory, the multivapor Radau reference,
  `dynamics/_parcel_exchange` use of RK stages and chemistry box intervals
  have separate acceptance rules. The box can still fail after an internal
  solver step. Subclasses with altered defects or compensated updates
  need their own review.
- `inverse_condensation` uses fixed Euler growth. `inverse_chemistry` and
  `_discovery_trajectory` have separate differentiable stages. No attribution
  follows from shared array types or a shared rate kernel.

The remaining modules cover prepared and resident scheduling, fixed process
updates, configuration, transfer, checkpoint and archive storage, diagnostics,
recording, fitting, and observation operators. None is treated as a call to
the three CPU pairs or either deterministic composition on that basis.
Their physical methods, such as CCN activation and optics, require separate
review. Existing method-specific credits are independent.

# Prescribed flow and CFD replay

Use the cavity replay to compare Particula with a passive tracer transported by
OpenFOAM on the same geometry and at matched times. The periodic
stratocumulus case adds a complementary check using an analytical
dry-air mass streamfunction.

| Case and forcing | Reference and result | Tested path and limits |
| --- | --- | --- |
| [Marine stratocumulus](../../examples/gas-transport/stratocumulus_eddy.py), steady wind and dry-air face transfers | Ascent from 500 to 750 m at initial east coordinate 250 m took 280.5223 s by parcel integration and streamline quadrature. Maximum tracer mass residual was below 3 × 10⁻¹⁶ over 600 s on 32 × 32 and 64 × 64 meshes. | Host parcel tracing and CUDA grid transport on RTX 5060. After 600 s the freely advected patch had RMS width 79.4 m. The 64 × 64 field had width 107.5 m. This passive transport comparison excludes turbulent mixing and cloud microphysics. |

<!-- STUDY_LIST_START -->
- [Can Particula reproduce the cavity’s tracer circulation?](cavity_replay.py)
<!-- STUDY_LIST_END -->

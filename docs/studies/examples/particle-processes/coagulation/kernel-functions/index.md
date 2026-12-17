# Kernel functions

To compare bin totals with a continuous distribution, start with the
[matched calculation](coagulation_basic_3_compared.py). Both populations
start at 8 × 10⁸ m⁻³ on the same 140 radius nodes. The standalone PMF
and PDF examples start with different aerosols, so their losses also
depend on the initial abundance and size distribution.

All four examples run Brownian coagulation for 200 s on the CPU. Choose
the one that matches the quantity you have.

| Starting quantity | Lognormal radius scale | Initial number per m³ | How to check the loss |
| --- | --- | ---: | --- |
| [Number per bin](coagulation_basic_1_pmf.py) | 80 nm | 5 × 10⁸ | Subtract the final sum from the initial sum. |
| [Number per metre of radius](coagulation_basic_2_pdf.py) | 120 nm | 8 × 10⁸ | Integrate each density on the radius grid in metres. |
| [Individual particles](coagulation_basic_4_particleresolved.py) | 80 and 200 nm | 1.2 × 10⁷ | Count the lost unit-weight particles and divide by the sample volume. |

<!-- STUDY_LIST_START -->
- [A compact comparison of bin totals and radius densities](coagulation_basic_3_compared.py)
- [A compact particle-resolved collision calculation](coagulation_basic_4_particleresolved.py)
- [A compact PDF coagulation calculation](coagulation_basic_2_pdf.py)
- [A compact PMF coagulation calculation](coagulation_basic_1_pmf.py)
<!-- STUDY_LIST_END -->

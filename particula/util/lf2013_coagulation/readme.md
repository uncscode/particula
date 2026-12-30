# Bundled LF2013 table files

The bundled files describe the [López-Yglesias and Flagan flux model](https://doi.org/10.1080/02786826.2013.783684).
The [Caltech supplement](https://authors.library.caltech.edu/records/3d8n9-e1k40)
for the flux model has 12-term flux fits, while these files use 24 terms.
Their coefficients differ even at charge zero. The provenance of the exact
bundled flux coefficients remains unverified across all charge states.

Each row gives particle charge, the polynomial coefficients $B_i(k)$,
minimum and maximum relative errors, and minimum and maximum valid radii
in metres. The bundled flux files use 24 terms ($I=23$) and the bundled
steady-state distributions use 12 terms ($I=11$).

$$g(k)=10^{\Sigma_{i=0}^{I}B_{i}(k)(\log_{10}(a_{p}))^i}$$

where $k$ is the charge state, and $a_p$ is the radius of the particle
in meters.

| File | Description |
| - | - |
| S1 | Flux Coefficients for negative "air" ions to conductive particles where $\beta_{k,i}\geq10^{-15}$ at 101325 Pa and 298.15 K. |
| S2 | Flux Coefficients for positive "air" ions to conductive particles where $\beta_{k,i}\geq10^{-15}$ at 101325 Pa and 298.15 K. |
| S3 | Steady State distribution for "air" ions and conductive particles where $\frac{N_{k}}{Z}\geq10^{-5}$ at 101325 Pa and 298.15 K.|
| S4 | Flux Coefficients for negative water ions to conductive particles where $\beta_{k,i}\geq10^{-15}$ at 101325 Pa and 298.15 K. |
| S5 | Flux Coefficients for positive water ions to conductive particles where $\beta_{k,i}\geq10^{-15}$ at 101325 Pa and 298.15 K. |
| S6 | Steady State distribution for water ions and conductive particles where $\frac{N_{k}}{Z}\geq10^{-5}$ at 101325 Pa and 298.15 K. |
| S7 | Flux Coefficients for negative "air" ions to conductive particles where $\beta_{k,i}\geq10^{-15}$ at 4480 Pa and 218.15 K. |
| S8 | Flux Coefficients for positive "air" ions to conductive particles where $\beta_{k,i}\geq10^{-15}$ at 4480 Pa and 218.15 K. |
| S9 | Steady State distribution for "air" ions and conductive particles where $\frac{N_{k}}{Z}\geq10^{-5}$ at 4480 Pa and 218.15 K. |
| S10 | Flux Coefficients for negative water ions to conductive particles where $\beta_{k,i}\geq10^{-15}$ at 4480 Pa and 218.15 K.  |
| S11 | Flux Coefficients for positive water ions to conductive particles where $\beta_{k,i}\geq10^{-15}$ at 4480 Pa and 218.15 K. |
| S12 | Steady State distribution for water ions and conductive particles where $\frac{N_{k}}{Z}\geq10^{-5}$ at 4480 Pa and 218.15 K. |
| S13 | Flux Coefficients for negative "air" ions to polystyrene particles where $\beta_{k,i}\geq10^{-15}$ at 101325 Pa and 298.15 K. |
| S14 | Flux Coefficients for positive "air" ions to polystyrene particles where $\beta_{k,i}\geq10^{-15}$ at 101325 Pa and 298.15 K. |
| S15 | Steady State distribution for "air" ions and polystyrene particles where $\frac{N_{k}}{Z}\geq10^{-5}$ at 101325 Pa and 298.15 K. |

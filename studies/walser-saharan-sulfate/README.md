# Sulfate source and activation in Saharan air near Barbados

The registered example uses the compact analysis.zip and runs on CPU. To redraw the eight figures, extract analysis.zip in an empty folder and run the figure commands in its README.

To rerun the numerical calculations, copy the simulation scripts into that extracted directory. Provide a separate Particula checkout at 1b5a238502a32ee5b4de1479fb457764edcc6f99, its development Python environment with Warp 1.11.1 and a supported CUDA GPU. Install rsvg-convert for the two diagrams. From the extracted directory run:

    python replay.py --checkout /path/to/pinned/particula --out /new/path/to/results

The study used Python 3.12, NumPy 2.3.4, SciPy 1.16.2, Matplotlib 3.10.7 and a GeForce RTX 5060. The script checks the checkout revision, runs the same simulation stages used to produce the reviewed evidence, and compares the eight fresh plots against their archived hashes. Rendering bytes can depend on installed fonts and tool versions. The archived tables and numerical checks provide comparisons across environments. Source notes in analysis.zip identify the papers, instrument responses, digitization and experimental uncertainties.

# Time one aerosol step on your CPU and GPU

Extract the entire ZIP and run these commands from the directory containing
this file. Use Python 3.12 or newer in a virtual environment. The following
command installs the Particula source revision used by these scripts, including
the plotting extra. An existing environment with that checkout also works.

```bash
python -m pip install 'particula[plot] @ https://github.com/uncscode/particula/archive/22a21b425d8eacef7ed033171bacd231d4750e55.zip'
```

## Redraw the published plots

The six JSON reports in `docs/data/gpu/` include individual trials. Plotting
uses Particula's Matplotlib paper style and runs on a CPU.

```bash
python -m scripts.gpu_studies.condensation_reduction_figure --output condensation.png
python -m scripts.gpu_studies.coagulation_work_split_figure --output coagulation.png
python -m scripts.gpu_studies.extent_figure --input docs/data/gpu/extent-slots.json docs/data/gpu/extent-single-upper.json --output single-box.png
python -m scripts.gpu_studies.extent_figure --input docs/data/gpu/extent-boxes.json docs/data/gpu/extent-upper.json --output multiple-boxes.png
```

## Profile this machine

Fresh measurements require Linux, a CUDA-capable NVIDIA GPU and working
`nvidia-smi`. Each command gives one sweep a four-minute budget, including
warm-ups and CPU comparisons, and allows up to 30 seconds per size. A report
records completed repetitions and the reason each series stopped. A first
CUDA compilation can use the whole per-size budget. Increase `--point-seconds`
and `--seconds` if that happens.

```bash
python -m scripts.gpu_studies.maximum_extent --layout slots --growth 4 --seconds 240 --point-seconds 30 --output my-single-box.json
python -m scripts.gpu_studies.extent_figure --input my-single-box.json --output my-single-box.png
python -m scripts.gpu_studies.maximum_extent --layout boxes --slots-per-box 1024 --seconds 240 --point-seconds 30 --output my-multiple-boxes.json
python -m scripts.gpu_studies.extent_figure --input my-multiple-boxes.json --output my-multiple-boxes.png
```

Each step advances 0.01 s of simulation time. The panels show the minimum
complete wall time across repeats, observed board memory occupancy, and the
ratio of CPU to GPU minima at matched shapes. The JSON also records the
median, mean and synchronized advance time. Use `--help` for options such as
the memory target, CPU size limit, repetition count and workloads. The
default target is 90% of board memory. Coagulation only pairs particles
within the same physical box.

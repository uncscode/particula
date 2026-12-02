# Same Ubuntu toolchain for the standalone CPU build and NVIDIA development image.
ARG BASE=ubuntu:24.04@sha256:261d8cb462e9e7dba34577fd5e443220b1d9cc650157958bbab4523a5c5124e2
FROM ${BASE}
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake curl gfortran git libblas-dev \
    libboost-dev libcurl4-openssl-dev libhdf5-openmpi-dev liblapack-dev \
    libnetcdf-dev libnetcdff-dev libopenmpi-dev libpnetcdf-dev libyaml-cpp-dev \
    netcdf-bin openmpi-bin perl pkg-config python3-dev python3-venv wget \
    zlib1g-dev && rm -rf /var/lib/apt/lists/*
RUN for lib in netcdf netcdff pnetcdf; do \
      ln -sf /usr/lib/x86_64-linux-gnu/lib${lib}.so /usr/lib/lib${lib}.so; \
    done
ENV VIRTUAL_ENV=/opt/particula-env
ENV PATH=/opt/particula-env/bin:${PATH}
COPY requirements.txt /opt/eamxx-requirements.txt
RUN python3 -m venv "$VIRTUAL_ENV" && pip install --no-cache-dir -r /opt/eamxx-requirements.txt
ENV SCREAM_INPUT_ROOT=/work/inputdata

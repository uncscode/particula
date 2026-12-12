"""Resident dilution and chamber survival for weighted statistical particles."""

import json

import numpy as np
import warp as wp

from particula import _cpu_batch
from particula.dynamics.statistical_loss import (
    _restore_loss_box,
    empty_sink,
    get_loss_layout,
    get_stream_keys,
    validate_process,
)
from particula.gpu.kernels import _statistical_loss as kernels
from particula.particles._statistical.packet_ops import MIN_POSITIVE_COUNT
from particula.particles.statistical_archive import pack, unpack


def _chamber(process, dilution):
    """Copy validated physical chamber constants, preserving signed fields."""
    chamber = kernels.Chamber()
    if dilution is not None:
        chamber.coefficient = dilution
        return chamber
    from particula.execution.prepared_processes import _wall_loss_plan

    strategy = process.wall_loss_strategy
    values = _wall_loss_plan(strategy, statistical=True).values
    chamber.eddy = values["wall_eddy_diffusivity"]
    geometry = values["geometry"]
    if geometry == "spherical":
        chamber.kind, chamber.radius = 1, values["chamber_radius"]
    else:
        chamber.kind = 2
        if geometry == "cylindrical":
            diameter = 2 * values["chamber_radius"]
            dimensions = (diameter, diameter, values["chamber_height"])
        else:
            dimensions = values["chamber_dimensions"]
        chamber.length, chamber.width, chamber.height = dimensions
    if values["mode"] == "coupled":
        chamber.field = values["wall_electric_field"]
        if geometry == "cylindrical":
            chamber.kind = 3
            chamber.radius = values["chamber_radius"]
        elif geometry == "rectangular" and values["field_axis"] == "y":
            chamber.length, chamber.width = chamber.width, chamber.length
    elif values["mode"] == "charged":
        chamber.charged = 1
        chamber.field = strategy._resolve_electric_field()
        chamber.scale = strategy._geometry_scale
        if not np.isfinite(chamber.field):
            raise ValueError("wall electric field must be finite")
    return chamber


def _check_status(codes):
    """Raise a physical or RNG error before publishing a staged operation."""
    bad = np.flatnonzero(codes)
    if len(bad):
        index = bad[0]
        code = codes[index]
        if code == -4:
            raise OverflowError(
                f"statistical loss RNG counter exhausted in box {index}"
            )
        messages = {
            -1: "invalid temperature or pressure",
            -2: "invalid wall coefficient",
            -3: "binomial survival requires integral cohort counts up to 2**53",
            -5: "statistical sink exceeds fp64 range",
            -6: "invalid gas inventory",
            -7: "binomial survival exceeds the rare-event work limit",
        }
        raise ValueError(f"{messages[code]} in box {index}")


def _read_state(state):
    """Reconstruct host geometry and validate device ledger coordinates."""
    required = {"initial_header", "count", "counter", "stream_keys", "elapsed"}
    sinks = {"sink." + name for name in empty_sink(1, 1, 1)}
    if {k for k in state if not k.startswith("initial.")} != required | sinks:
        raise ValueError("invalid statistical loss checkpoint fields")
    header = state["initial_header"]
    if header.dtype != np.uint8 or header.ndim != 1:
        raise ValueError("invalid statistical loss checkpoint header")
    template = unpack(
        json.loads(header.tobytes().decode()),
        {k[8:]: v for k, v in state.items() if k.startswith("initial.")},
    )
    layout = get_loss_layout(template)
    counts = [layout.box_arrays(i)[1] for i in range(template.n_boxes)]
    expected = (template.n_boxes, max(1, max(map(len, counts))))
    count = state["count"]
    if (
        count.dtype != np.float64
        or count.shape != expected
        or not np.isfinite(count).all()
        or np.any(count < 0)
        or state["counter"].dtype != np.uint64
        or state["counter"].shape != (template.n_boxes,)
        or state["stream_keys"].dtype != np.uint64
        or state["stream_keys"].shape != (template.n_boxes,)
    ):
        raise ValueError(
            "invalid statistical loss checkpoint dimensions or values"
        )
    get_stream_keys(template, state["stream_keys"])
    elapsed = state["elapsed"]
    if (
        elapsed.shape != ()
        or elapsed.dtype != np.float64
        or not np.isfinite(elapsed)
        or elapsed < 0
    ):
        raise ValueError("invalid statistical loss elapsed duration")
    for index, original in enumerate(counts):
        initial = template.boxes[index]
        if (
            np.any(count[index, : len(original)] > original)
            or np.any(count[index, len(original) :])
            or state["counter"][index] < initial.rng[1]
            or not np.isfinite(initial.clock + elapsed)
            or (
                elapsed == 0
                and (
                    not np.array_equal(count[index, : len(original)], original)
                    or state["counter"][index] != initial.rng[1]
                )
            )
        ):
            raise ValueError("invalid statistical loss survivor ledger")
        mass, _, charge, _ = layout.box_arrays(index)
        _restore_loss_box(
            layout,
            index,
            mass,
            count[index, : len(original)],
            charge,
            float(elapsed),
        )
    gas_sink = state["sink.gas_mass"]
    if gas_sink.ndim != 2 or gas_sink.shape[0] != template.n_boxes:
        raise ValueError("invalid statistical gas sink shape")
    sink = empty_sink(template.n_boxes, template.n_species, gas_sink.shape[1])
    for name, value in sink.items():
        observed = state["sink." + name]
        if (
            value.shape != observed.shape
            or observed.dtype != np.float64
            or not np.isfinite(observed).all()
            or (name != "charge" and np.any(observed < 0))
        ):
            raise ValueError("invalid statistical sink ledger")
    return template


class WarpStatisticalLoss:
    """Keep wet masses, survivor counts and box RNG state on one device."""

    def __init__(self, particles, *, device, stream_keys=None):
        """Bind the initial shape geometry and resident extensive inventory.

        Args:
            particles (StatisticalParticleData): Native statistical population.
            device (str or wp.Device): Explicit Warp execution device.
            stream_keys (Sequence[int], optional): One distinct unsigned 64-bit
                sampling key per box in logical parcel order.
        """
        self._layout = get_loss_layout(particles)
        self.device = str(wp.get_device(device))
        self.n_boxes = particles.n_boxes
        self._elapsed = 0.0
        arrays = [self._layout.box_arrays(i) for i in range(self.n_boxes)]
        slots = max(1, max(len(count) for _, count, _, _ in arrays))
        self._shape = (self.n_boxes, slots)
        mass = np.zeros((*self._shape, particles.n_species + 1))
        count = np.zeros(self._shape)
        radius = np.zeros(self._shape)
        effective = np.zeros(self._shape)
        charge = np.zeros(self._shape, dtype=np.int64)
        density = np.r_[particles.density, 1000.0]
        self._survivor_check_floor = np.zeros(self.n_boxes)
        for box, (wet, members, charges, _) in enumerate(arrays):
            if members.size:
                # Bound both the physical endpoint and its packet count after
                # binary row scaling. Loss can only reduce the largest row.
                endpoints = self._layout.packets[box]["node_count"]
                shares = endpoints / endpoints.sum(1, keepdims=True)
                with np.errstate(over="ignore", divide="ignore"):
                    self._survivor_check_floor[box] = (
                        2
                        * MIN_POSITIVE_COUNT
                        * max(1.0, members.max())
                        / shares[endpoints > 0].min()
                    )
            live = slice(0, len(members))
            volumes = (wet / density).sum(axis=1)
            mass[box, live] = wet
            radius[box, live] = np.cbrt(volumes * (3 / (4 * np.pi)))
            effective[box, live] = wet.sum(axis=1) / volumes
            count[box, live] = members
            charge[box, live] = charges
        self._mass = wp.array(mass, device=self.device)
        self._radius = wp.array(radius, device=self.device)
        self._effective = wp.array(effective, device=self.device)
        self._count = wp.array(count, device=self.device)
        self._charge = wp.array(charge, device=self.device)
        self._volume = wp.array(particles.volume.copy(), device=self.device)
        self._key = wp.array(
            get_stream_keys(particles, stream_keys).copy(), device=self.device
        )
        self._counter = wp.array(
            np.array([box.rng[1] for box in particles.boxes], dtype=np.uint64),
            device=self.device,
        )
        self.last_sink = empty_sink(self.n_boxes, particles.n_species, 0)

    def _field(self, value, name):
        """Bind scalar or per-box fp64 forcing on the selected device."""
        if isinstance(value, wp.array):
            if (
                value.dtype != wp.float64
                or value.shape != (self.n_boxes,)
                or str(value.device) != self.device
            ):
                raise ValueError(
                    f"{name} requires one fp64 device value per box"
                )
            return value
        raw = np.asarray(value)
        if raw.dtype.kind not in "fiu" or raw.shape not in (
            (),
            (self.n_boxes,),
        ):
            raise ValueError(f"invalid {name} forcing")
        return wp.array(
            np.broadcast_to(raw, (self.n_boxes,)).astype(float),
            device=self.device,
        )

    def _forcing(self, temperature, pressure, gas, dilution):
        """Bind parcel forcing and validate the mutable gas destination."""
        if (
            not isinstance(gas, wp.array)
            or gas.dtype != wp.float64
            or gas.ndim != 2
            or gas.shape[0] != self.n_boxes
            or str(gas.device) != self.device
        ):
            raise ValueError(
                "gas_concentration requires a device fp64 (box, gas) matrix"
            )
        if not gas.is_contiguous:
            raise ValueError("statistical gas concentration must be contiguous")
        tfield = self._field(temperature, "temperature")
        pfield = self._field(pressure, "pressure")
        if dilution is not None:
            for forcing in (tfield, pfield):
                if (
                    gas.ptr < forcing.ptr + forcing.size * 8
                    and forcing.ptr < gas.ptr + gas.size * 8
                ):
                    raise ValueError("gas concentration aliases parcel forcing")
        return tfield, pfield

    def step(
        self, process, temperature, pressure, time_step, *, gas_concentration
    ):
        """Advance weighted survivors and atomically remove diluted gas.

        Args:
            process (WallLoss or Dilution): Configured native loss runnable.
            temperature (float or array): Gas temperature [K], scalar or one
                value per box. Device arrays must use float64.
            pressure (float or array): Gas pressure [Pa], scalar or one value
                per box. Device arrays must use float64.
            time_step (float): Finite nonnegative duration [s].
            gas_concentration (wp.array): Contiguous float64 device array of
                shape (boxes, gases) [kg/m³]. Only dilution modifies it.

        Returns:
            sink (dict): Removed physical number, water mass [kg] and signed
                charge [elementary charges] per box, plus dry species mass
                [kg] by box and species and gas mass [kg] by box and gas.

        Raises:
            ValueError: For invalid forcing, configuration, inventory or
                unsupported sampling conditions.
            OverflowError: If a box exhausts its sampling counter.
        """
        duration = _cpu_batch.duration(time_step, 1)
        dilution = validate_process(process)
        chamber = _chamber(process, dilution)
        gas = gas_concentration
        tfield, pfield = self._forcing(temperature, pressure, gas, dilution)
        elapsed = self._elapsed + duration
        if not np.isfinite(elapsed) or any(
            not np.isfinite(box.clock + elapsed)
            or (duration and box.clock + elapsed <= box.clock + self._elapsed)
            for box in self._layout.template.boxes
        ):
            raise ValueError("statistical loss clock cannot advance")
        sink = empty_sink(
            self.n_boxes, self._layout.template.n_species, gas.shape[1]
        )
        if not duration:
            self.last_sink = sink
            return {k: v.copy() for k, v in sink.items()}
        status = wp.zeros(self.n_boxes, dtype=wp.int32, device=self.device)
        depth = wp.empty_like(self._count)
        result = wp.empty_like(self._count)
        counter = wp.clone(self._counter)
        starts = wp.empty(self._shape, dtype=wp.uint64, device=self.device)
        wp.launch(
            kernels.integrated_loss,
            self._shape,
            inputs=[
                chamber,
                tfield,
                pfield,
                self._radius,
                self._effective,
                self._charge,
                self._count,
                duration,
                depth,
                status,
            ],
            device=self.device,
        )
        stochastic = int(process.statistical_survival == "binomial")
        if stochastic:
            wp.launch(
                kernels.reserve_tickets,
                self.n_boxes,
                inputs=[self._count, depth, counter, starts, status],
                device=self.device,
            )
        wp.launch(
            kernels.apply_survival,
            self._shape,
            inputs=[
                self._count,
                depth,
                self._key,
                starts,
                stochastic,
                status,
                result,
            ],
            device=self.device,
        )
        totals = wp.empty(
            (self.n_boxes, self._mass.shape[2] + 3),
            dtype=wp.float64,
            device=self.device,
        )
        wp.launch(
            kernels.reduce_sink,
            (self.n_boxes, self._mass.shape[2] + 2),
            inputs=[
                self._count,
                result,
                self._mass,
                self._charge,
                totals,
                status,
            ],
            device=self.device,
        )
        gas_result = wp.empty_like(gas)
        gas_removed = wp.empty_like(gas)
        if gas.size:
            gas_depth = 0.0 if dilution is None else dilution * duration
            wp.launch(
                kernels.gas_survival,
                gas.shape,
                inputs=[
                    gas,
                    self._volume,
                    gas_depth,
                    gas_result,
                    gas_removed,
                    status,
                ],
                device=self.device,
            )
        _check_status(status.numpy())
        values = totals.numpy()
        smallest = values[:, -1]
        at_risk = np.flatnonzero(
            (smallest > 0) & (smallest <= self._survivor_check_floor)
        )
        for box in at_risk:
            # Only extreme counts need the full packet check before committing.
            mass, initial, charges, _ = self._layout.box_arrays(box)
            _restore_loss_box(
                self._layout,
                box,
                mass,
                result[int(box)].numpy()[: len(initial)],
                charges,
                elapsed,
            )
        sink.update(
            number=values[:, 0].copy(),
            dry_species_mass=values[:, 1:-3].copy(),
            water_mass=values[:, -3].copy(),
            charge=values[:, -2].copy(),
        )
        if gas.size:
            sink["gas_mass"] = gas_removed.numpy().copy()
            if dilution is not None:
                wp.copy(gas, gas_result)
        self._count, self._counter, self._elapsed = result, counter, elapsed
        self.last_sink = sink
        return {k: v.copy() for k, v in sink.items()}

    def to_cpu(self):
        """Return a native population with its clocks, RNG and live flanks."""
        result = self._layout.template.copy()
        count = self._count.numpy()
        counter = self._counter.numpy()
        boxes = []
        for index in range(self.n_boxes):
            mass, initial, charge, _ = self._layout.box_arrays(index)
            box = _restore_loss_box(
                self._layout,
                index,
                mass,
                count[index, : len(initial)],
                charge,
                self._elapsed,
            )
            box.rng[1] = counter[index]
            boxes.append(box)
        result.boxes = tuple(boxes)
        result.validate_representation()
        return result

    def checkpoint_state(self):
        """Export detached numeric fields for exact continuation."""
        header, arrays = pack(self._layout.template)
        state = {
            "initial_header": np.frombuffer(
                json.dumps(header).encode(), np.uint8
            ).copy(),
            "count": self._count.numpy().copy(),
            "counter": self._counter.numpy().copy(),
            "stream_keys": self._key.numpy().copy(),
            "elapsed": np.asarray(self._elapsed),
        }
        state.update(
            {"initial." + name: value.copy() for name, value in arrays.items()}
        )
        state.update(
            {
                "sink." + name: value.copy()
                for name, value in self.last_sink.items()
            }
        )
        return state

    @staticmethod
    def validate_checkpoint_state(state):
        """Validate the checkpoint on the host and return its box count."""
        return _read_state(state).n_boxes

    @classmethod
    def from_checkpoint_state(cls, state, *, device):
        """Restore member geometry, survivors and RNG continuation."""
        owner = cls(
            _read_state(state), device=device, stream_keys=state["stream_keys"]
        )
        owner._count = wp.array(state["count"].copy(), device=owner.device)
        owner._counter = wp.array(state["counter"].copy(), device=owner.device)
        owner._elapsed = float(state["elapsed"])
        owner.last_sink = {
            name[5:]: value.copy()
            for name, value in state.items()
            if name.startswith("sink.")
        }
        return owner

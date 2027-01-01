"""Resident dilution and chamber survival for weighted statistical particles."""

import json

import numpy as np
import warp as wp

from particula import _cpu_batch
from particula._citation_guard import seen_marks
from particula.dynamics.statistical_loss import (
    _restore_loss_box,
    _restore_trace_sink,
    _trace_sink_materials,
    empty_sink,
    get_loss_layout,
    get_stream_keys,
    validate_process,
)
from particula.gpu.kernels import _statistical_loss as kernels
from particula.gpu.kernels import _statistical_loss_opt as opt_kernels
from particula.particles._statistical.packet_ops import MIN_POSITIVE_COUNT
from particula.particles.statistical_archive import pack, unpack


def _validate_algorithm_mode(algorithm_mode):
    """Validate statistical loss algorithm_mode."""
    if not isinstance(algorithm_mode, str) or algorithm_mode not in (
        "optimized",
        "reference",
    ):
        raise ValueError("algorithm_mode must be 'optimized' or 'reference'")
    return algorithm_mode


def _chamber(process, dilution):
    """Copy validated physical chamber constants, preserving signed fields."""
    return _loss_configuration(process, dilution)[0]


def _loss_configuration(process, dilution):
    """Retain the neutral geometry before a cylinder maps to a box."""
    chamber = kernels.Chamber()
    if dilution is not None:
        chamber.coefficient = dilution
        return chamber, None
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
    return chamber, geometry if values["mode"] == "neutral" else None


def _record_loss(
    values, gas, dilution, geometry, stochastic, *, optimized, fused_depth=None
):
    """Use the accepted host ledger without reading any more device state."""
    if seen_marks() is None or dilution == 0.0:
        return
    from particula.citations._collection import mark

    # Empty slots contribute nothing. The minimum surviving count is zero
    # or +inf for an empty box, depending on the reduction. A complete
    # removal still has a positive sink even though no members survive.
    smallest = values[:, -1]
    removed = np.any(values[:, 0] > 0)
    live = np.isfinite(values[:, :-1]).all() and (
        removed or np.any(np.isfinite(smallest) & (smallest > 0))
    )
    # Only fused expected dilution bypasses attenuation at zero depth.
    # A supplied positive rate times a short step can round to zero.
    particle_decay = live and not stochastic and fused_depth != 0.0
    if dilution is not None and (gas.size or particle_decay):
        mark("dilution.decay")
    if not live:
        return
    # Transport guards can return zero for any shape in either mode.
    # A zero sink cannot distinguish those cases from genuine survival.
    if geometry is not None and removed:
        mark(f"wall.{geometry}")
    mark(
        "loss.statistical.binomial"
        if stochastic
        else "loss.statistical.expected"
    )
    if optimized:
        # Warp can use one lane on CPU even with launch_tiled.
        implementation = "tiled.cuda" if gas.device.is_cuda else "optimized.cpu"
    else:
        implementation = "serial.cuda" if gas.device.is_cuda else "serial.cpu"
    mark(f"loss.statistical.sink.{implementation}")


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


def _read_state(state):  # noqa: C901
    """Reconstruct host geometry and validate device ledger coordinates."""
    required = {"initial_header", "count", "counter", "stream_keys", "elapsed"}
    sinks = {"sink." + name for name in empty_sink(1, 1, 1)}
    present = {k for k in state if not k.startswith("initial.")}
    optional = {"algorithm_mode"} if "algorithm_mode" in present else set()
    if present != required | sinks | optional:
        raise ValueError("invalid statistical loss checkpoint fields")
    algorithm_mode = "optimized"
    if "algorithm_mode" in state:
        mode_arr = state["algorithm_mode"]
        if (
            mode_arr.shape != ()
            or mode_arr.dtype != np.int64
            or int(mode_arr.item()) != 1
        ):
            raise ValueError(
                "invalid statistical loss checkpoint algorithm_mode"
            )
        algorithm_mode = "reference"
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
    return template, algorithm_mode


class WarpStatisticalLoss:
    """Keep wet masses, survivor counts and box RNG state on one device."""

    def __init__(
        self,
        particles,
        *,
        device,
        stream_keys=None,
        algorithm_mode="optimized",
    ):
        """Bind the initial shape geometry and resident extensive inventory.

        Args:
            particles (StatisticalParticleData): Native statistical population.
            device (str or wp.Device): Explicit Warp execution device.
            stream_keys (Sequence[int], optional): One distinct unsigned 64-bit
                sampling key per box in logical parcel order.
            algorithm_mode (str): Implementation mode: ``"optimized"``
                (default, per-box gas reuse, fused expected survival, tiled
                sink reduction, and reused scratch) or ``"reference"``
                (textbook per-slot kernels).
        """
        self.algorithm_mode = _validate_algorithm_mode(algorithm_mode)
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
        self._trace_materials = [
            _trace_sink_materials(packet) for packet in self._layout.packets
        ]
        self._trace_boxes = np.array(
            [bool(m.size) for m in self._trace_materials]
        )
        for box, (wet, members, charges, _) in enumerate(arrays):
            if members.size:
                # A whole subgroup can require more moment headroom than
                # the largest flank. Bound the scale by the combined counts
                # and include the smallest possible dry diameter factor.
                packet = self._layout.packets[box]
                endpoints = packet["node_count"]
                material = packet["node_mass"]
                smallest = material[material > 0].min()
                shares = endpoints / endpoints.sum(1, keepdims=True)
                with np.errstate(
                    over="ignore", under="ignore", divide="ignore"
                ):
                    diameter = np.cbrt(smallest / packet["rho"].max())
                    total = members.sum()
                    self._survivor_check_floor[box] = (
                        2
                        * MIN_POSITIVE_COUNT
                        * max(1.0, total)
                        / shares[endpoints > 0].min()
                        / min(1.0, smallest)
                        / min(1.0, diameter)
                    )
                    # Even a finite sink can leave more physical kg than
                    # float64 can hold. Require preflight if this bound
                    # approaches overflow, including reduction roundoff.
                    if total * material.max() >= np.finfo(float).max / 2:
                        self._survivor_check_floor[box] = np.inf
            live = slice(0, len(members))
            volumes = (wet / density).sum(axis=1)
            mass[box, live] = wet
            # Only sink reductions use this buffer. Preflight computes
            # trace columns from endpoints, avoiding a spurious overflow
            # from adding rounded products on the device.
            mass[box, live, self._trace_materials[box]] = 0.0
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
        self._opt_scratch = None

    def _get_opt_scratch(self, gas_shape):
        """Allocate or reuse device scratch for algorithm_mode='optimized'."""
        cache = self._opt_scratch
        if cache is None:
            cache = {
                "gas_transport": wp.empty(
                    (self.n_boxes, 2), dtype=wp.float64, device=self.device
                ),
                "status": wp.zeros(
                    self.n_boxes, dtype=wp.int32, device=self.device
                ),
                "depth": wp.empty_like(self._count),
                "result": wp.empty_like(self._count),
                "counter": wp.empty_like(self._counter),
                "starts": wp.empty(
                    self._shape, dtype=wp.uint64, device=self.device
                ),
                "totals": wp.empty(
                    (self.n_boxes, self._mass.shape[2] + 3),
                    dtype=wp.float64,
                    device=self.device,
                ),
                "gas_shape": None,
                "gas_result": None,
                "gas_removed": None,
                "tfield": wp.empty(
                    self.n_boxes, dtype=wp.float64, device=self.device
                ),
                "pfield": wp.empty(
                    self.n_boxes, dtype=wp.float64, device=self.device
                ),
            }
            self._opt_scratch = cache
        if cache["gas_shape"] != gas_shape:
            cache["gas_shape"] = gas_shape
            cache["gas_result"] = wp.empty(
                gas_shape, dtype=wp.float64, device=self.device
            )
            cache["gas_removed"] = wp.empty(
                gas_shape, dtype=wp.float64, device=self.device
            )
        return cache

    def _field_into(self, value, name, target):
        """Bind scalar, host, or device fp64 forcing reusing target buffer."""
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
        target.assign(
            np.ascontiguousarray(
                np.broadcast_to(raw, (self.n_boxes,)), dtype=np.float64
            )
        )
        return target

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

    def _forcing(self, temperature, pressure, gas, dilution, *, cache=None):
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
        if cache is not None:
            tfield = self._field_into(
                temperature, "temperature", cache["tfield"]
            )
            pfield = self._field_into(pressure, "pressure", cache["pfield"])
        else:
            tfield = self._field(temperature, "temperature")
            pfield = self._field(pressure, "pressure")
        if gas.size and dilution is not None:
            for forcing in (tfield, pfield):
                if (
                    gas.ptr < forcing.ptr + forcing.size * 8
                    and forcing.ptr < gas.ptr + gas.size * 8
                ):
                    raise ValueError("gas concentration aliases parcel forcing")
        return tfield, pfield

    def _preflight_survivors(self, result, values, elapsed):
        """Validate extreme packets and their sinks before the buffer swap."""
        smallest = values[:, -1]
        at_risk = (smallest > 0) & (smallest <= self._survivor_check_floor)
        for box in np.flatnonzero(at_risk | self._trace_boxes):
            mass, initial, charges, _ = self._layout.box_arrays(box)
            survivors = result[int(box)].numpy()[: len(initial)]
            _restore_loss_box(
                self._layout, box, mass, survivors, charges, elapsed
            )
            materials = self._trace_materials[box]
            if materials.size:
                current = self._count[int(box)].numpy()[: len(initial)]
                _restore_trace_sink(
                    self._layout,
                    box,
                    initial,
                    current - survivors,
                    materials,
                    values[box, 1:-2],
                )

    def step(  # noqa: C901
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
                shape (boxes, gases) [kg/m³]. Use (boxes, 0) for particles
                alone. Only dilution modifies this array.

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
        process_mode = _validate_algorithm_mode(
            getattr(process, "algorithm_mode", self.algorithm_mode)
        )
        if process_mode != self.algorithm_mode:
            raise ValueError(
                "process.algorithm_mode must match carrier algorithm_mode"
            )
        chamber, geometry = _loss_configuration(process, dilution)
        gas = gas_concentration
        cache = (
            self._get_opt_scratch(gas.shape)
            if self.algorithm_mode == "optimized"
            and isinstance(gas, wp.array)
            and gas.ndim == 2
            and gas.shape[0] == self.n_boxes
            else None
        )
        tfield, pfield = self._forcing(
            temperature, pressure, gas, dilution, cache=cache
        )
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
        stochastic = int(process.statistical_survival == "binomial")
        if self.algorithm_mode == "optimized":
            if cache is None:
                cache = self._get_opt_scratch(gas.shape)
            status = cache["status"]
            status.zero_()
            depth = cache["depth"]
            result = cache["result"]
            counter = cache["counter"]
            starts = cache["starts"]
            totals = cache["totals"]
            gas_result = cache["gas_result"]
            gas_removed = cache["gas_removed"]
            gas_transport = cache["gas_transport"]
            c_kind = int(chamber.kind)
            c_charged = int(chamber.charged)
            c_field = float(chamber.field)
            fused_sink = (not stochastic) and (
                c_kind == 0
                or (c_kind == 1 and c_charged == 0 and c_field == 0.0)
            )
            if c_kind == 0:
                if fused_sink:
                    wp.launch(
                        opt_kernels.validate_tp_and_init_sink,
                        self.n_boxes,
                        inputs=[tfield, pfield, totals, status],
                        device=self.device,
                    )
                else:
                    wp.launch(
                        opt_kernels.validate_tp_only,
                        self.n_boxes,
                        inputs=[tfield, pfield, status],
                        device=self.device,
                    )
            elif fused_sink:
                wp.launch(
                    opt_kernels.loss_gas_transport_and_init_sink,
                    self.n_boxes,
                    inputs=[tfield, pfield, gas_transport, totals, status],
                    device=self.device,
                )
            else:
                wp.launch(
                    opt_kernels.loss_gas_transport,
                    self.n_boxes,
                    inputs=[tfield, pfield, gas_transport, status],
                    device=self.device,
                )
            depth_val = None
            if stochastic:
                wp.copy(counter, self._counter)
                wp.launch(
                    opt_kernels.integrated_loss_from_gas,
                    self._shape,
                    inputs=[
                        chamber,
                        tfield,
                        gas_transport,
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
            elif c_kind == 0:
                depth_val = float(chamber.coefficient) * float(duration)
                surv_factor = (
                    float(np.exp(-depth_val))
                    if np.isfinite(depth_val) and 0.0 <= depth_val <= 700.0
                    else 0.0
                )
                raw_blks = (
                    max(self._shape[1], 1) + opt_kernels.BLOCK_DIM - 1
                ) // opt_kernels.BLOCK_DIM
                n_blks = min(raw_blks, max(1, 64 // max(self.n_boxes, 1)))
                wp.launch_tiled(
                    opt_kernels.fused_dilution_expected_loss_and_sink_tiled,
                    dim=[self.n_boxes, n_blks],
                    inputs=[
                        self._count,
                        self._mass,
                        self._charge,
                        depth_val,
                        surv_factor,
                        wp.int32(n_blks),
                        result,
                        totals,
                        status,
                    ],
                    block_dim=opt_kernels.BLOCK_DIM,
                    device=self.device,
                )
            elif c_kind == 1 and c_charged == 0 and c_field == 0.0:
                raw_blks = (
                    max(self._shape[1], 1) + opt_kernels.BLOCK_DIM - 1
                ) // opt_kernels.BLOCK_DIM
                n_blks = min(raw_blks, max(1, 128 // max(self.n_boxes, 1)))
                wp.launch_tiled(
                    opt_kernels.fused_spherical_neutral_expected_loss_and_sink_tiled,
                    dim=[self.n_boxes, n_blks],
                    inputs=[
                        float(chamber.eddy),
                        float(chamber.radius),
                        tfield,
                        gas_transport,
                        self._radius,
                        self._effective,
                        self._count,
                        self._mass,
                        self._charge,
                        duration,
                        wp.int32(n_blks),
                        result,
                        totals,
                        status,
                    ],
                    block_dim=opt_kernels.BLOCK_DIM,
                    device=self.device,
                )
            else:
                wp.launch(
                    opt_kernels.fused_expected_loss,
                    self._shape,
                    inputs=[
                        chamber,
                        tfield,
                        gas_transport,
                        self._radius,
                        self._effective,
                        self._charge,
                        self._count,
                        duration,
                        result,
                        status,
                    ],
                    device=self.device,
                )
            if not fused_sink:
                wp.launch_tiled(
                    opt_kernels.reduce_sink_tiled,
                    dim=[self.n_boxes, self._mass.shape[2] + 2],
                    inputs=[
                        self._count,
                        result,
                        self._mass,
                        self._charge,
                        totals,
                        status,
                    ],
                    block_dim=opt_kernels.BLOCK_DIM,
                    device=self.device,
                )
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
            self._preflight_survivors(result, values, elapsed)
            sink.update(
                number=values[:, 0].copy(),
                dry_species_mass=values[:, 1:-3].copy(),
                water_mass=values[:, -3].copy(),
                charge=values[:, -2].copy(),
            )
            if gas.size and dilution is not None:
                sink["gas_mass"] = gas_removed.numpy().copy()
                wp.copy(gas, gas_result)
            # Atomic buffer swap on success
            cache["result"] = self._count
            self._count = result
            if stochastic:
                cache["counter"] = self._counter
                self._counter = counter
            self._elapsed = elapsed
            self.last_sink = sink
            output = {k: v.copy() for k, v in sink.items()}
            _record_loss(
                values,
                gas,
                dilution,
                geometry,
                stochastic,
                optimized=True,
                fused_depth=depth_val,
            )
            return output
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
        self._preflight_survivors(result, values, elapsed)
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
        output = {k: v.copy() for k, v in sink.items()}
        _record_loss(
            values, gas, dilution, geometry, stochastic, optimized=False
        )
        return output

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
        if self.algorithm_mode == "reference":
            state["algorithm_mode"] = np.asarray(1, dtype=np.int64)
        return state

    @staticmethod
    def validate_checkpoint_state(state):
        """Validate the checkpoint on the host and return its box count."""
        template, _ = _read_state(state)
        return template.n_boxes

    @classmethod
    def from_checkpoint_state(cls, state, *, device):
        """Restore member geometry, survivors and RNG continuation."""
        template, algorithm_mode = _read_state(state)
        owner = cls(
            template,
            device=device,
            stream_keys=state["stream_keys"],
            algorithm_mode=algorithm_mode,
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

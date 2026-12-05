"""Differentiate a fixed SiMBA network through deterministic chamber growth."""

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import warp as wp
from scipy.special import ndtri

from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.binding import _compile_network
from particula.dynamics.chemistry.observations import ObservationSeries
from particula.execution import _discovery_trajectory as kernels
from particula.execution import chamber_observation as measurement
from particula.execution._discovery_measurements import observe_number_spectrum


@dataclass(frozen=True)
class VaporExchange:
    """Paired phases of one compound and its constant transport properties."""

    gas: str
    particle: str
    diffusivity_m2_s: float
    mean_free_path_m: float


@dataclass(frozen=True)
class SeededChamber:
    """Fixed chemistry, seed composition, instrument and chamber conditions.

    Densities (kg/m³) and initial seed volume fractions are keyed by particle
    species. Gas and particle species require declared molar masses. A flat
    interface, ideal activities and unit accommodation define vapor exchange.
    """

    mechanism: ReactionMechanism
    density: dict[str, float]
    seed_fractions: dict[str, float]
    exchange: tuple[VaporExchange, ...]
    organic: tuple[str, ...]
    measured_gases: tuple[str, ...]
    edges_m: tuple[float, ...]
    log_response_width: float
    cohorts: int


@dataclass
class Trajectory:
    """Predictions, final inventories, loss and optional derivatives."""

    predictions: np.ndarray
    final_state: np.ndarray
    species: tuple[str, ...]
    loss: float | None
    gradients: dict[str, np.ndarray]
    transfer_bytes: dict[str, int]
    channels: tuple[tuple[str, str], ...] = ()


def _vector(values, length, label):
    array = np.asarray(values, dtype=float)
    if (
        array.shape != (length,)
        or not np.isfinite(array).all()
        or np.any(array < 0)
    ):
        raise ValueError(
            f"Invalid {label}: expected {length} nonnegative finite values"
        )
    return array


def _compile(chamber):
    mechanism = chamber.mechanism
    names = tuple(n for n, _ in mechanism.species)
    gases = {n for n in names if n.startswith("gas:")}
    particles = set(names) - gases
    masses = dict(mechanism.declared_masses)
    if set(masses) != set(names) or set(chamber.density) != particles:
        raise ValueError("Declare all molar masses and all particle densities")
    if (
        not set(chamber.seed_fractions) <= particles
        or not set(chamber.organic) <= particles
    ):
        raise ValueError(
            "Seed fractions and organic inventory require particle species"
        )
    if not set(chamber.measured_gases) <= gases:
        raise ValueError("Invalid measured gas")
    fractions = _vector(
        [chamber.seed_fractions.get(n, 0.0) for n in names],
        len(names),
        "seed fractions",
    )
    if not np.isclose(sum(fractions), 1.0, rtol=0, atol=1e-12) or any(
        not np.isfinite(v) or v <= 0 for v in chamber.density.values()
    ):
        raise ValueError("Invalid seed volume fractions or particle densities")
    vol = [
        masses[n] / chamber.density[n] if n in particles else 0.0 for n in names
    ]
    composition = dict(mechanism.species)
    change, _, _ = _compile_network(
        mechanism, composition, [masses[n] for n in names]
    )
    phase, first, second = [], [], []
    for reaction in mechanism.reactions:
        lhs = [
            names.index(n) for n, order in reaction.orders for _ in range(order)
        ]
        if reaction.law != "constant" or len(lhs) not in (1, 2):
            raise ValueError(
                "Expected constant unimolecular or bimolecular rates"
            )
        phase.append(int(names[lhs[0]] in particles))
        first.append(lhs[0])
        second.append(lhs[1] if len(lhs) == 2 else -1)

    _validate_exchange(chamber, gases, particles, masses, composition)
    return names, masses, vol, fractions, (phase, first, second, change)


def _validate_exchange(chamber, gases, particles, masses, composition):
    if len({(p.gas, p.particle) for p in chamber.exchange}) != len(
        chamber.exchange
    ):
        raise ValueError("Duplicate vapor exchange pair")
    for pair in chamber.exchange:
        if (
            pair.gas not in gases
            or pair.particle not in particles
            or not np.isclose(
                masses[pair.gas], masses[pair.particle], rtol=1e-12, atol=0
            )
        ):
            raise ValueError(
                "Exchange requires matching gas and particle molar masses"
            )
        if (
            composition[pair.gas]
            and composition[pair.particle]
            and composition[pair.gas] != composition[pair.particle]
        ):
            raise ValueError(
                "Exchange species have different elemental compositions"
            )
        if not all(
            np.isfinite(v) and v > 0
            for v in (pair.diffusivity_m2_s, pair.mean_free_path_m)
        ):
            raise ValueError("Invalid vapor transport properties")


def _measurement_grid(chamber, times, max_step, observations, gradient, seed):
    if seed[0] <= 0 or seed[1] <= 0 or seed[2] < 1 or chamber.cohorts < 1:
        raise ValueError("Invalid lognormal seed population")
    times = np.asarray(times, dtype=float)
    if (
        times.ndim != 1
        or not len(times)
        or not np.isfinite(times).all()
        or times[0] < 0
        or np.any(np.diff(times) <= 0)
        or not np.isfinite(max_step)
        or max_step <= 0
    ):
        raise ValueError("Invalid observation times or step")
    edges = _vector(chamber.edges_m, len(chamber.edges_m), "edges")
    if (
        not len(edges)
        or edges[0] <= 0
        or np.any(np.diff(edges) <= 0)
        or not np.isfinite(chamber.log_response_width)
        or chamber.log_response_width <= 0
    ):
        raise ValueError("Invalid size instrument")
    if observations is not None and not np.array_equal(
        observations.times, times
    ):
        raise ValueError("Observation times do not match")
    if gradient and observations is None:
        raise ValueError("A gradient requires observations")
    return times, edges


def _transfers(device):
    """Count explicit input and output tensor bytes for a CUDA replay."""
    traffic = {"host_to_device": 0, "device_to_host": 0}
    cuda = wp.get_device(device).is_cuda

    def upload(x, dtype, trainable=False):
        array = wp.array(x, dtype=dtype, device=device, requires_grad=trainable)
        if cuda:
            traffic["host_to_device"] += array.size * (
                8 if dtype == wp.float64 else 4
            )
        return array

    def download(array):
        host = array.numpy()
        if cuda:
            traffic["device_to_host"] += host.nbytes
        return host

    return upload, download, traffic


def _response_controls(responses, calibration, gradient):
    bounds = tuple(
        bound for response in responses for bound in response.calibration_bounds
    )
    limits = np.array(bounds).reshape(-1, 2)
    calibration = np.asarray(calibration, dtype=float)
    if (
        calibration.shape != (len(limits),)
        or not np.isfinite(calibration).all()
        or not np.isfinite(limits).all()
        or np.any(limits[:, 1] < limits[:, 0])
        or np.any(calibration < limits[:, 0])
        or np.any(calibration > limits[:, 1])
    ):
        raise ValueError("Invalid response calibration values or bounds")
    if gradient and any(not response.differentiable for response in responses):
        raise ValueError("Gradient requested through a discontinuous response")
    return bounds, calibration


def _bind_responses(responses, names, calibration, ints, empty, run):
    bindings = []
    offset = 0
    for response in responses:
        ids = ints(measurement.bind_species(response, names))
        count_params = len(response.calibration_bounds)
        controls = empty(count_params)
        if count_params:
            run(
                measurement.extract_values,
                count_params,
                [calibration, offset, controls],
            )
        bindings.append((response, ids, controls))
        offset += count_params

    return bindings


class _DeviceProgram:
    """Bind static data and either queue replay launches or stream one solve."""

    def __init__(self, device, gradient, stream):
        self.device = device
        self.gradient = gradient
        self.stream = stream
        self.operations = []
        self.upload, self.download, self.traffic = _transfers(device)

    def floats(self, values):
        return self.upload(values, wp.float64)

    def ints(self, values):
        return self.upload(np.asarray(values, dtype=np.int32), wp.int32)

    def empty(self, shape):
        return wp.empty(
            shape,
            dtype=wp.float64,
            device=self.device,
            requires_grad=self.gradient,
        )

    def run(self, kernel, dim, args):
        if self.stream:
            wp.launch(kernel, dim=dim, inputs=args, device=self.device)
        else:
            self.operations.append((kernel, dim, args))


def _chamber_steps(program, chamber, names, kinetics, mv, params, shape, bad):
    """Bind the reusable physical state and midpoint stage kernels."""
    floats, ints = program.floats, program.ints
    empty, run = program.empty, program.run
    n = chamber.cohorts
    path = floats([p.mean_free_path_m for p in chamber.exchange])
    diffusion = floats([p.diffusivity_m2_s for p in chamber.exchange])
    pairs = len(chamber.exchange)
    pmap = ints([names.index(p.particle) for p in chamber.exchange])
    gmap = ints([names.index(p.gas) for p in chamber.exchange])
    ix = [ints(col) for col in kinetics]

    def geometry(state):
        bulk = empty((n, 4))
        inventory = empty((n, 4))
        run(kernels.inventory, n, [state, mv, inventory])
        run(kernels.geometry, n, [inventory, bulk])
        return bulk

    def slope(state, purge_rate):
        bulk = geometry(state)
        flux = empty((n, pairs))
        if pairs:
            run(
                kernels.exchange,
                (n, pairs),
                [
                    state,
                    bulk,
                    gmap,
                    pmap,
                    diffusion,
                    path,
                    params["saturation"],
                    flux,
                ],
            )
        rhs = empty(shape)
        run(
            kernels.derivative,
            shape,
            [
                state,
                bulk,
                flux,
                gmap,
                pmap,
                params["rates"],
                *ix,
                params["seed"],
                purge_rate,
                rhs,
            ],
        )
        return rhs

    def advance(state, rhs, dt):
        result = empty(shape)
        run(kernels.advance, shape, [state, rhs, dt, result, bad])
        return result

    return geometry, slope, advance


class ChamberReplay:
    """Reusable chamber trajectory, observation schedule and Gaussian loss.

    Construction binds species and allocates device buffers once. Controls,
    observations and channel calibration use the units of `simulate_chamber`.
    A replay instance owns mutable scratch space and serves one fit at a time.
    """

    def __init__(
        self,
        chamber,
        times,
        *,
        dose,
        rates,
        saturation,
        seed,
        max_step,
        device,
        observations=None,
        gradient=False,
        responses=(),
        channels=None,
        exposure_starts=None,
        purge=None,
        calibration=(),
        _stream=False,
    ):
        """Bind kernels, covariance and the exposure grid."""
        names, masses, vol, frac, kinetics = _compile(chamber)
        ns = len(names)
        gas_ids = [i for i, n in enumerate(names) if n.startswith("gas:")]
        d = np.zeros(ns)
        d[gas_ids] = _vector(dose, len(gas_ids), "dose")
        inputs = dict(
            dose=d,
            rates=_vector(rates, len(kinetics[0]), "rates"),
            saturation=_vector(saturation, len(chamber.exchange), "saturation"),
            seed=_vector(seed, 4, "seed"),
        )
        responses = tuple(responses)
        self.bounds, inputs["calibration"] = _response_controls(
            responses, calibration, gradient
        )
        times, edges = _measurement_grid(
            chamber, times, max_step, observations, gradient, seed
        )
        program = _DeviceProgram(device, gradient, _stream)
        self.operations = program.operations
        floats, ints = program.floats, program.ints
        empty, run = program.empty, program.run
        params = {
            k: program.upload(v, wp.float64, gradient)
            for k, v in inputs.items()
        }
        n = chamber.cohorts
        shape = (n + 1, 2 * ns + 1)
        mv = floats(vol)
        mass = floats([masses[k] for k in names])
        organic = ints([k in chamber.organic for k in names])
        gases = ints([names.index(k) for k in chamber.measured_gases])
        cutoffs = floats(edges)
        bad = wp.zeros(1, dtype=int, device=device)

        geometry, slope, advance = _chamber_steps(
            program, chamber, names, kinetics, mv, params, shape, bad
        )
        layout = measurement.channel_layout(chamber, responses)
        self.channels, selection = measurement.selected_channels(
            layout, channels
        )
        grid, samples = measurement.sample_grid(
            times, exposure_starts, len(selection), max_step, purge
        )
        bindings = _bind_responses(
            responses, names, params["calibration"], ints, empty, run
        )
        state = empty(shape)
        run(
            kernels.initialize,
            shape,
            [
                params["dose"],
                params["seed"],
                floats(ndtri((np.arange(n) + 0.5) / n)),
                floats(frac),
                mv,
                state,
            ],
        )
        self.prediction = empty((len(times), len(selection)))
        if _stream:
            self.prediction.zero_()

        def observe(state, samples_at_time):
            bulk = geometry(state)
            diam, count = empty((1, n)), empty((1, n))
            run(kernels.cohort_observables, n, [bulk, diam, count])
            bins = empty((1, len(edges) + 1))
            run(
                observe_number_spectrum,
                bins.shape,
                [diam, count, cutoffs, chamber.log_response_width, bins],
            )
            out = empty(len(chamber.measured_gases) + len(edges) + 2)
            run(
                kernels.observe,
                out.shape,
                [state, bins, mass, organic, gases, out],
            )
            combined = empty(len(layout))
            run(measurement.copy_channel, out.size, [out, 0, combined])
            offset = out.size
            for response, ids, controls in bindings:
                values = empty(len(response.channels))
                run(
                    response.kernel,
                    values.size,
                    [
                        *(
                            {"state": state, "geometry": bulk}[f]
                            for f in response.fields
                        ),
                        ids,
                        controls,
                        values,
                    ],
                )
                run(
                    measurement.copy_channel,
                    values.size,
                    [values, offset, combined],
                )
                offset += values.size
            rows, cols, weights = zip(*samples_at_time, strict=True)
            run(
                measurement.exposure_add,
                len(rows),
                [
                    combined,
                    ints(rows),
                    ints(cols),
                    ints(selection[list(cols)]),
                    floats(weights),
                    self.prediction,
                ],
            )

        for step, end in enumerate(grid):
            if step:
                start = grid[step - 1]
                dt = end - start
                purge_rate = purge.rate_at(start) if purge else 0.0
                midpoint = advance(state, slope(state, purge_rate), dt / 2)
                state = advance(state, slope(midpoint, purge_rate), dt)
            if samples[step]:
                observe(state, samples[step])
        self.loss = None
        self.constant = 0.0
        if observations is not None:
            factors, self.constant = measurement.whitening(
                observations, len(selection)
            )
            self.loss = empty(1)
            self.loss.fill_(self.constant)
            white = empty(self.prediction.shape)
            run(
                measurement.whiten_residual,
                self.prediction.shape,
                [
                    self.prediction,
                    floats(np.nan_to_num(observations.values)),
                    floats(factors),
                    white,
                ],
            )
            run(
                measurement.gaussian_loss,
                self.prediction.shape,
                [white, self.loss],
            )
        self.bad = bad
        self.device = wp.get_device(device)
        self.controls = params
        self.names = names
        self.gas_ids = gas_ids
        self.download = program.download
        self.traffic = program.traffic
        self.state = state
        self.gradient = gradient
        self.trainable_arrays = tuple(
            {
                id(a): a
                for _, _, args in self.operations
                for a in args
                if isinstance(a, wp.array) and a.grad is not None
            }.values()
        )

    def run(self, gradient=False):
        """Evaluate the replay, keeping all intermediate arrays on device."""
        if gradient and not self.gradient:
            raise ValueError("Bind the replay with gradients enabled")
        self.bad.zero_()
        self.prediction.zero_()
        if self.loss is not None:
            self.loss.fill_(self.constant)
        tape = wp.Tape() if gradient else None
        with tape if tape is not None else nullcontext():
            for kernel, dim, args in self.operations:
                wp.launch(kernel, dim=dim, inputs=args, device=self.device)
        if tape is not None:
            # Every differentiable array is reused across fits. A fresh Tape
            # has no gradient registry until backward, so clear array adjoints.
            for array in self.trainable_arrays:
                array.grad.zero_()
            tape.backward(self.loss)

    def result(self, gradient=False):
        """Download diagnostics after the requested trajectory has completed."""
        if self.download(self.bad)[0]:
            raise ValueError("Invalid trajectory stage; reduce max_step")
        predictions = self.download(self.prediction)
        if not np.isfinite(predictions).all():
            raise ValueError("Nonfinite observation")
        loss = None if self.loss is None else float(self.download(self.loss)[0])
        gradients = {}
        if gradient:
            gradients = {
                key: self.download(value.grad)
                for key, value in self.controls.items()
            }
            gradients["dose"] = gradients["dose"][self.gas_ids]
            if not self.bounds:
                del gradients["calibration"]
        return Trajectory(
            predictions,
            self.download(self.state),
            self.names,
            loss,
            gradients,
            self.traffic.copy(),
            self.channels,
        )


def simulate_chamber(
    chamber: SeededChamber,
    times,
    *,
    dose,
    rates,
    saturation,
    seed,
    max_step,
    device,
    observations: ObservationSeries | None = None,
    gradient=False,
    responses=(),
    channels=None,
    exposure_starts=None,
    purge=None,
    calibration=(),
) -> Trajectory:
    """Integrate a seeded chamber and evaluate named response kernels.

    Dose is mol/m³ air in sorted gas-species order. Rates follow mechanism
    order and saturation (mol/m³) follows exchange order. Seed controls are
    number/m³, median diameter (m), geometric SD, and wall loss at 100 nm
    (1/s). Times and maximum step are seconds. Default output is measured gas
    and suspended organic mass (kg/m³), then number/m³ per size bin including
    tails. Pass ordered (name, unit) pairs to select or reorder channels.
    NaN observations mask individual readings. Exposure starts broadcast over
    time × channel. GasPurge accumulates removed moles in the gas row's second
    species block. External ChamberResponse kernels run on the same Warp tape.
    """
    replay = ChamberReplay(
        chamber,
        times,
        dose=dose,
        rates=rates,
        saturation=saturation,
        seed=seed,
        max_step=max_step,
        device=device,
        observations=observations,
        gradient=gradient,
        responses=responses,
        channels=channels,
        exposure_starts=exposure_starts,
        purge=purge,
        calibration=calibration,
        _stream=not gradient,
    )
    if gradient:
        replay.run(True)
    return replay.result(gradient)

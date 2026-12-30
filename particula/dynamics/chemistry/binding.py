"""Resolve native gas identities and compile molar kinetic coefficients."""

from dataclasses import dataclass
from math import ulp
from sys import float_info

import numpy as np

from particula.dynamics.chemistry.mechanism import (
    MCM_SPECIES_PREFIX,
    ReactionMechanism,
)
from particula.util.constants import GAS_CONSTANT

# The native reaction retains the source ID even after serialization.
# This isolated law requires the original catalog selection and gas budget.
CH4_OH_SOURCE = (
    "waccm:TSMLT1@"
    "7da64ddd0dc06f4a6be51c3bd5b26eca3f56d5bf9aab21f3022b1fe6228cef3d/CH4_OH"
)


def _resolve_species(mechanism, gas, overrides):
    names = tuple(gas.name)
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(
        set(names)
    ) != len(names):
        raise ValueError("gas layout requires unique nonblank names")
    overrides = {} if overrides is None else dict(overrides)
    species = dict(mechanism.species)
    if overrides.keys() - species.keys():
        raise ValueError("overrides reference unknown mechanism species")
    indices = _gas_indices(species, names, overrides)
    masses = tuple(float(gas.molar_mass[i]) for i in indices)
    if not all(np.isfinite(m) and m > 0 for m in masses):
        raise ValueError("bound species need finite positive gas molar masses")
    declared = dict(mechanism.declared_masses)
    for name, mass in zip(species, masses, strict=True):
        if name in declared and not np.isclose(
            mass, declared[name], rtol=1e-12, atol=0
        ):
            raise ValueError(f"{name}: gas molar mass disagrees with mechanism")
    return names, species, indices, masses


def _gas_indices(species, names, overrides):
    """Report every ambiguous or missing gas target before reading state."""
    indices = []
    owners: dict[str, list[str]] = {}
    errors = []
    for name in species:
        target = overrides.get(name, name[4:])
        if target not in names:
            errors.append(f"unmapped mechanism species {name}: {target!r}")
            continue
        owners.setdefault(target, []).append(name)
        indices.append(names.index(target))
    for target, mapped in owners.items():
        if len(mapped) > 1:
            errors.append(f"{mapped} map to the same gas column {target!r}")
    if errors:
        raise ValueError("\n".join(errors))
    return indices


def _sparse_stoichiometry(rows):
    """Compile reaction offsets, affected columns and signed coefficients."""
    values = np.asarray(rows, dtype=np.int64)
    reactions, columns = values.nonzero()
    offsets = np.r_[0, np.cumsum(np.bincount(reactions, minlength=len(rows)))]
    return offsets, columns, values[reactions, columns]


def _compile_network(mechanism, species, masses):
    stoichiometry, orders, parameters = [], [], []
    mechanism._validate_balances(dict(zip(species, masses, strict=True)))
    for reaction in mechanism.reactions:
        signed = reaction.signed_coefficients()
        coeffs = tuple(signed.get(n, 0) for n in species)
        stoichiometry.append(coeffs)
        orders.append(tuple(dict(reaction.orders).get(n, 0) for n in species))
        parameters.append(
            (
                reaction.coefficient,
                reaction.exponent,
                reaction.energy,
                reaction.reference_temperature,
            )
        )
    return tuple(stoichiometry), tuple(orders), tuple(parameters)


@dataclass(frozen=True)
class BoundMechanism:
    """Immutable layout and mechanism shared by CPU and device preparation.

    Matrix rows are reactions and columns follow the mechanism species order.
    Concentrations supplied to rate and Jacobian evaluation are mol/m³ of air.
    """

    mechanism: ReactionMechanism
    gas_names: tuple[str, ...]
    indices: tuple[int, ...]
    molar_masses: tuple[float, ...]
    stoichiometry: tuple
    orders: tuple
    parameters: tuple
    # Retain lock provenance and mandatory oxygen policy when this binding
    # is passed directly to a native process. No live gas arrays are retained.
    catalog_record: str | None = None
    catalog_channels: tuple[str, ...] = ()
    evolving_oxygen: bool = False
    # Set only for ordinary catalog boxes. Restricted channels instead
    # rebuild their binding from a reviewed selection or supplied history.
    _catalog_fingerprint: str | None = None

    @property
    def requires_excess_oxygen(self):
        """Whether this channel needs the locked oxygen-rich approximation."""
        from particula.dynamics.chemistry.catalog.reservoir import (
            requires_excess_oxygen,
        )

        return any(
            requires_excess_oxygen(r.name) for r in self.mechanism.reactions
        )

    @property
    def requires_species_lock(self):
        """Whether the gas identity is local to one proposed MCM correction."""
        return self.mechanism.reactions[0].name.startswith(MCM_SPECIES_PREFIX)

    @property
    def requires_photolysis(self):
        """Whether a reaction needs a supplied branch frequency."""
        return any(r.law == "photolysis" for r in self.mechanism.reactions)

    @property
    def requires_falloff(self):
        """Whether this binding uses EAM HO2NO2 falloff."""
        return self.mechanism.reactions[0].law == "e3sm_ho2no2"

    @property
    def requires_pressure(self):
        """Whether an EAM rate needs the current total air bath."""
        return (
            self.requires_falloff
            or self.mechanism.reactions[0].law == "e3sm_ho2_self"
        )

    @classmethod
    def from_gas(cls, mechanism, gas, overrides):
        """Compile layout indices, balance checks and rate parameters."""
        bound = cls._from_gas(mechanism, gas, overrides)
        if mechanism.reactions[0].law == "e3sm_ho2_self":
            raise ValueError("use bind_closed_box with a uci4 or uci5 lock")
        if bound.requires_excess_oxygen:
            raise ValueError("use bind_closed_box with the excess O2 lock")
        if bound.requires_species_lock:
            raise ValueError(
                "use bind_closed_box with the species correction lock"
            )
        return bound

    @classmethod
    def _from_gas(cls, mechanism, gas, overrides):
        """Compile before attaching the catalog record for restricted laws."""
        names, species, indices, masses = _resolve_species(
            mechanism, gas, overrides
        )
        stoichiometry, orders, parameters = _compile_network(
            mechanism, species, masses
        )
        return cls(
            mechanism,
            names,
            tuple(indices),
            masses,
            tuple(stoichiometry),
            tuple(orders),
            tuple(parameters),
        )

    def validate(self, gas):
        """Reject a stale ordered layout or mass before evaluating chemistry."""
        if (
            tuple(gas.name) != self.gas_names
            or tuple(gas.molar_mass[i] for i in self.indices)
            != self.molar_masses
        ):
            raise ValueError(
                "gas layout or molar masses changed; rebind the mechanism"
            )

    def _check_catalog_binding(self):
        """Validate the immutable source binding at public entry points."""
        if self.requires_excess_oxygen or self.requires_species_lock:
            from particula.dynamics.chemistry.catalog.closed_box import (
                _check_locked_binding,
            )

            _check_locked_binding(self)
            return
        if self.mechanism.reactions[0].law == "e3sm_ho2_self":
            from particula.dynamics.chemistry.catalog.closed_box import (
                _check_ho2_self_binding,
            )

            _check_ho2_self_binding(self)
            return
        if self.catalog_record is None and not self.requires_falloff:
            if (
                self.catalog_channels
                or self.evolving_oxygen
                or self._catalog_fingerprint is not None
            ):
                raise ValueError("catalog metadata requires a bound record")
            return
        from particula.dynamics.chemistry.catalog.closed_box import (
            _check_falloff_binding,
            _check_standard_binding,
        )

        if self.requires_falloff:
            _check_falloff_binding(self)
        else:
            _check_standard_binding(self)

    def kinetics(self, temperature, *, pressure=None):
        """Evaluate at fixed K and, for E3SM, total pressure in Pa."""
        self._check_catalog_binding()
        return self._kinetics(temperature, pressure=pressure)

    def _kinetics(self, temperature, *, pressure=None):
        """Use current conditions after checking the binding at setup."""
        if self.mechanism.reactions[0].law == "e3sm_ho2_self":
            from particula.dynamics.chemistry.catalog.closed_box import (
                _binding_record,
            )
            from particula.dynamics.chemistry.catalog.e3sm import ho2_self_rates
            from particula.util.constants import AVOGADRO_NUMBER

            option = _binding_record(self.catalog_record)["inputs"]["ho2_self"]
            rates = ho2_self_rates(
                temperature_k=temperature,
                pressure_pa=pressure,
                water_molecules_cm3=option["water_molecules_cm3"],
            )
            return MolarKinetics(
                np.array(self.stoichiometry).T,
                np.array(self.orders),
                np.array(
                    [rates[r.rsplit("/", 1)[1]] for r in self.catalog_channels]
                )
                * (AVOGADRO_NUMBER * 1e-6),
            )
        if self.requires_falloff:
            from particula.dynamics.chemistry.catalog.e3sm import ho2no2_rate

            rate = ho2no2_rate(temperature_k=temperature, pressure_pa=pressure)
            return MolarKinetics(
                np.array(self.stoichiometry).T,
                np.array(self.orders),
                np.array([rate.m3_per_mol_s]),
            )
        if self.requires_photolysis:
            raise ValueError("photolysis requires native CPU stage times")
        return MolarKinetics(
            np.array(self.stoichiometry).T,
            np.array(self.orders),
            _thermal_rates(self.parameters, temperature),
        )

    def _network_kinetics(self, temperature, index, branch):
        """Keep the time-dependent channel out of the thermal rate table."""
        thermal = self.parameters[:index] + self.parameters[index + 1 :]
        return _NetworkKinetics(
            branch.net,
            np.array(self.orders[:index] + self.orders[index + 1 :]),
            _thermal_rates(thermal, temperature),
            index,
            branch,
        )


def _thermal_rates(parameters, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("chemistry requires a finite positive temperature")
    coefficient, exponent, energy, reference = np.array(parameters).T
    rates = (
        coefficient
        * (temperature / reference) ** exponent
        * np.exp(-energy / (GAS_CONSTANT * temperature))
    )
    if not np.all(np.isfinite(rates)):
        raise ValueError("nonfinite Arrhenius coefficient")
    return rates


@dataclass(frozen=True)
class _NetworkKinetics:
    """Couple a supplied branch to thermal channels at each CPU stage."""

    net: np.ndarray
    orders: np.ndarray
    thermal: np.ndarray
    index: int
    branch: "_PhotolysisKinetics"

    def extent_rates(self, state, frequency):
        """Use the same trial inventory for all channels in mol/m³/s."""
        flux = self.branch.extent_rates(state, frequency)
        thermal = self.thermal * (state**self.orders).prod(axis=1)
        return np.insert(thermal, self.index, flux[0])


@dataclass(frozen=True)
class _PhotolysisKinetics:
    """First-order flux for one supplied branch in mol/m³/s."""

    net: np.ndarray
    reactant: int
    tolerance: float
    duration: float

    def extent_rates(self, state, frequency):
        """Apply a branch frequency in 1/s exactly once to mol/m³."""
        concentration = float(state[self.reactant])
        flux = concentration * frequency
        # A depleted branch can lose at most its remaining reactant. Keep
        # rounded fluxes, but reject subnormal resolution that could hide
        # material conversion over a very long history.
        if (
            flux < float_info.min
            and frequency
            and concentration > 0
            and concentration >= self.tolerance
            and ulp(0.0) * self.duration > self.tolerance
        ):
            raise ValueError("photolysis flux underflows over the interval")
        return np.array([flux])


@dataclass(frozen=True)
class MolarKinetics:
    """Rate of concentration change in mol/m³/s and its state derivative."""

    net: np.ndarray
    orders: np.ndarray
    coefficients: np.ndarray

    def extent_rates(self, state):
        """Return mol/m³/s per reaction for concentrations in mol/m³."""
        return self.coefficients * (state**self.orders).prod(axis=1)

    def rate(self, time, state):
        """Evaluate all reaction extents before summing species tendencies."""
        return self.net @ self.extent_rates(state)

    def jacobian(self, time, state):
        """Evaluate the rate derivative even at zero concentration."""
        jac = np.zeros((state.size, state.size))
        for j in range(state.size):
            powers = self.orders.copy()
            powers[:, j] = np.maximum(0, powers[:, j] - 1)
            jac[:, j] = self.net @ (
                self.coefficients
                * self.orders[:, j]
                * np.prod(state**powers, axis=1)
            )
        return jac


# Preserve the actual channel evaluators before any lazy capture imports.
_NATIVE_MOLAR_HOOKS = {"_kinetics": BoundMechanism._kinetics}
_NATIVE_NETWORK_HOOKS = {"_network_kinetics": BoundMechanism._network_kinetics}
_NATIVE_THERMAL = _thermal_rates
_NATIVE_MOLAR = MolarKinetics.extent_rates
_NATIVE_TENDENCY = MolarKinetics.rate
_NATIVE_NETWORK = _NetworkKinetics.extent_rates
_NATIVE_PHOTOLYSIS = _PhotolysisKinetics.extent_rates
_NATIVE_MOLAR_TYPE = MolarKinetics
_NATIVE_NETWORK_TYPE = _NetworkKinetics
_NATIVE_PHOTOLYSIS_TYPE = _PhotolysisKinetics
_NATIVE_JACOBIAN = MolarKinetics.jacobian

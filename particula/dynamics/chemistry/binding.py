"""Resolve native gas identities and compile molar kinetic coefficients."""

from dataclasses import dataclass
from math import ulp
from sys import float_info

import numpy as np

from particula.dynamics.chemistry.mechanism import ReactionMechanism
from particula.util.constants import GAS_CONSTANT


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
    indices = []
    for name in species:
        target = overrides.get(name, name[4:])
        if target not in names:
            raise ValueError(f"unmapped mechanism species {name}: {target!r}")
        indices.append(names.index(target))
    if len(set(indices)) != len(indices):
        raise ValueError("two mechanism species map to the same gas column")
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


def _sparse_stoichiometry(rows):
    """Compile reaction offsets, affected columns and signed coefficients."""
    values = np.asarray(rows, dtype=np.int64)
    reactions, columns = values.nonzero()
    offsets = np.r_[0, np.cumsum(np.bincount(reactions, minlength=len(rows)))]
    return offsets, columns, values[reactions, columns]


def _compile_network(mechanism, species, masses):
    stoichiometry, orders, parameters = [], [], []
    mass_by_name = dict(zip(species, masses, strict=True))
    for reaction in mechanism.reactions:
        lhs, rhs = dict(reaction.reactants), dict(reaction.products)
        signed = reaction.signed_coefficients()
        reaction.validate_masses(signed, mass_by_name)
        coeffs = tuple(signed.get(n, 0) for n in species)
        participants = lhs.keys() | rhs.keys()
        if all(species[n] for n in participants):
            atoms: dict[str, int] = {}
            for n, coefficient in zip(species, coeffs, strict=True):
                for element, count in species[n]:
                    atoms[element] = atoms.get(element, 0) + coefficient * count
            if any(atoms.values()):
                raise ValueError(
                    f"reaction {reaction.name}: elemental imbalance"
                )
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

    @property
    def requires_photolysis(self):
        """Whether this isolated channel needs the locked study history."""
        return self.mechanism.reactions[0].law == "photolysis"

    @property
    def requires_falloff(self):
        """Whether this binding needs total air pressure as well as kelvin."""
        return self.mechanism.reactions[0].law == "e3sm_ho2no2"

    @classmethod
    def from_gas(cls, mechanism, gas, overrides):
        """Compile layout indices, balance checks and rate parameters."""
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
        if self.catalog_record is None and not self.requires_falloff:
            return
        from particula.dynamics.chemistry.catalog.closed_box import (
            _binding_inputs,
            _check_falloff_binding,
        )

        if self.requires_falloff:
            _check_falloff_binding(self)
        elif not self.requires_photolysis:
            inputs = _binding_inputs(self.catalog_record)
            if "falloff" in inputs:
                raise ValueError("falloff inputs require the E3SM mechanism")
            if "photolysis" in inputs:
                raise ValueError("supplied J requires the photolysis mechanism")

    def kinetics(self, temperature, *, pressure=None):
        """Evaluate at fixed K and, for E3SM falloff, total pressure in Pa."""
        self._check_catalog_binding()
        return self._kinetics(temperature, pressure=pressure)

    def _kinetics(self, temperature, *, pressure=None):
        """Use current conditions after checking the binding at setup."""
        if self.requires_falloff:
            from particula.dynamics.chemistry.catalog.e3sm import ho2no2_rate

            rate = ho2no2_rate(temperature_k=temperature, pressure_pa=pressure)
            return MolarKinetics(
                np.array(self.stoichiometry).T,
                np.array(self.orders),
                np.array([rate.m3_per_mol_s]),
            )
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("chemistry requires a finite positive temperature")
        if self.requires_photolysis:
            raise ValueError("photolysis requires native CPU stage times")
        coefficient, exponent, energy, reference = np.array(self.parameters).T
        rates = (
            coefficient
            * (temperature / reference) ** exponent
            * np.exp(-energy / (GAS_CONSTANT * temperature))
        )
        if not np.all(np.isfinite(rates)):
            raise ValueError("nonfinite Arrhenius coefficient")
        return MolarKinetics(
            np.array(self.stoichiometry).T, np.array(self.orders), rates
        )


@dataclass(frozen=True)
class _PhotolysisKinetics:
    """First-order flux for the single reviewed channel in mol/m³/s."""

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
        return self.coefficients * np.prod(state**self.orders, axis=1)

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

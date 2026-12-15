
# Object‑Oriented Patterns

Particula mixes a functional “core” with a small, carefully chosen set of object‑oriented design patterns.

The goal is to give **researchers who are new to programming** a mental map for how the library is organized and why certain classes look the way they do.

---

## 1. Why design patterns?

Design patterns are reusable solutions to common software problems.  
They offer three big advantages:

1. A shared vocabulary – “Strategy”, “Builder”, “Factory” tell collaborators (and LLMs!) instantly what to expect.
2. Separation of concerns – each class has one clear job, making the code easier to test and swap.
3. Future proofing – performance upgrades or new physical models can be slotted in without touching user scripts.

If these terms are new to you, **don’t panic**. The next sections introduce each pattern and show how Particula uses it.

---

## 2. Key patterns used in Particula

### 2.1 Strategy – selecting “how”

Problem solved: *“I need to choose between different algorithms at run‑time.”*

General idea  
```text
Context ──> StrategyA
        │
        └──> StrategyB
```

Particula examples  
• `TurbulentShearCoagulationStrategy` – calls the correct turbulence kernel.  
• `VaporPressureStrategy` (and its concrete subclasses) – picks the physical equation for a gas.

Take‑away: **A “Strategy” object is just a plug‑in.** Swap it out, the rest of the simulation keeps running.

---

### 2.2 Builder – piecing together valid objects

A builder collects settings until it has enough information to construct a
strategy. Try this in a fresh session. Catch the missing fluid density,
then give the same builder the last setting and try again.

```python
import particula as par

builder = (
    par.dynamics.TurbulentShearCoagulationBuilder()
    .set_distribution_type("discrete")
    .set_turbulent_dissipation(0.01, "m^2/s^3")
)
try:
    builder.build()
except ValueError as error:
    print(error)

shear = builder.set_fluid_density(1.225, "kg/m^3").build()
print(shear.distribution_type)
```

The first message names `fluid_density`. The second call produces a strategy
for `discrete` bins. To use it, supply a matching population when you call
`kernel`. The builder has never seen that population and cannot check its
radii or counts.

### 2.3 Factory – hiding construction complexity

Problem solved: *“I want one function that returns a ready‑to‑use object, but internally different builders/strategies decide what’s best.”*

Executable Particula example:
```python
import particula as par
strategy = par.particles.ActivityFactory().get_strategy("mass_ideal")
```


Particula example  
• `ActivityFactory` selects a supported activity strategy from an explicit name;
it does not infer a physical model from a species name.

---

### 2.4 Decorator – adding orthogonal behavior

Problem solved: *“I need to add validation or logging without touching the original function.”*

Particula example  
```python
from particula.util.validate_inputs import validate_inputs

@validate_inputs({"radius": "positive"})
def sphere_volume(radius):
    return 4.0 / 3.0 * 3.141592653589793 * radius**3
```
`@validate_inputs` throws a helpful error before the computation starts.

---

### 2.5 Mixin – small capability boosters

Problem solved: *“Several unrelated classes need the same micro‑feature.”*

Example (conceptual)  
```text
class ChargeMixin:
    def get_charge_density(self): …

class Particle(ChargeMixin, BaseParticle): …
```

Builder mixins supply reusable setters, such as `BuilderMolarMassMixin`.
The diagram above is conceptual pseudocode, not an importable particle API.

---

### 2.6 Abstract Base Class (ABC) – enforcing an interface

Python code can be “duck‑typed”, but aerosols need guarantees!  
`BuilderABC`, `DistributionStrategy`, and `VaporPressureStrategy` define required methods (`build`, `pure_vapor_pressure`, …).  
Concrete subclasses must implement them or Python raises a clear error.

---

### 2.7 Template Method – fixed skeleton, overridable steps

`RunnableSequence` keeps the loop logic (“for each process: run, pass aerosol to next”), while each individual `Runnable` supplies the physics in its `execute` method.

---

### 2.8 Composition > Inheritance

“Favor composition over inheritance” is the golden rule that keeps Particula’s
class tree shallow.  
Instead of a deep hierarchy like

```text
BaseParticle
└── BrownianParticle
    └── ChargedBrownianParticle
        └── …
```

Particula builds objects out of **smaller collaborating parts**:

```python
from runpy import run_path

example = run_path("docs/studies/tutorials/building-an-aerosol/native_state_access.py")
build_aerosol = example["build_aerosol"]
build_condensation = example["build_condensation"]

aerosol = build_aerosol()  # native particle, full gas and environment containers
process = build_condensation(aerosol.gas)  # explicit physics and species mapping
assert process.condensation_strategy is not None
```

• Native `Aerosol` holds `ParticleData`, `GasData`, and `EnvironmentData` by identity.
• A process owns its physical strategies and mapping; they are not injected into
  a particle carrier.

Benefits  
– no “diamond” problems,  
– compatible container replacement is validated before publication; layout
  changes require new process configuration,
– unit tests target one responsibility at a time.

---

### 2.9 Behavior, abstraction & naming rules

Particula leans on the four classic OO pillars:  

| Pillar          | In practice                                                                      |
|-----------------|----------------------------------------------------------------------------------|
| Encapsulation   | Native data stores arrays; `ParticleData.radii` derives radius from mass and density. Processes own physical behavior. |
| Abstraction     | Public API says *what* (“get mass”), strategies hide *how* (Brownian vs Gopalakrishnan). |
| Inheritance     | Kept minimal—mainly `ABC` bases and tiny mixins. Used for defining interfaces for strategies   |
| Polymorphism    | Choose a compatible process strategy with the same interface and admitted population kind.       |

#### Naming quick‑reference  

* Functions that *return a value* → `get_<quantity>()`  
* Classes that *encapsulate a pattern* → `<Descriptor><PatternName>`  
  – `BrownianCoagulationBuilder`, `BuckVaporPressureStrategy`, `RunnableSequence`

Sticking to these names makes **grep**, IDE auto‑complete and LLM help far
more effective for beginners.

---

## 3. How the patterns cooperate

Follow the [turbulent shear calculation](design-patterns.md) through
three decisions.

1. If a configuration file supplies the name `"turbulent_shear"`,
   `CoagulationFactory` selects the builder. In Python you can also
   instantiate the builder directly as above.
2. The builder uses a shared setter for dissipation. Its validation
   decorator rejects negative values, and `build()` checks for required
   settings before returning the strategy.
3. The strategy evaluates a kernel for the supplied sizes. A
   [coagulation runnable](../../guide/processes/coagulation.md) uses the
   strategy to advance an aerosol. Use a sequence when you also need to
   run another process, such as wall loss.

## 4. Cheat‑sheet for new users

| Pattern   | You will see it as…                         | What to remember |
|-----------|---------------------------------------------|------------------|
| Strategy  | `*Strategy` classes                         | A plug‑in algorithm |
| Builder   | `*Builder` classes                          | Step‑wise, validated construction |
| Factory   | `*Factory.get_strategy()`                         | One‑line object creation |
| Decorator | `@validate_inputs`              | Adds checks around a function |
| Mixin     | `BuilderMolarMassMixin`               | Supplies a single feature |
| ABC       | Classes inheriting from `*ABC`               | Enforces required methods/interfaces |
| Template  | `RunnableSequence` + `RunnableABC`          | Fixed loop, custom steps |


---

## Example

### Builder Pattern with Inline Comments

Run the following block independently with
[unit conversion support](../../guide/getting-started/installation/index.md)
(Pint). Each row of `masses` represents one particle size and the single
column represents one material. The builder converts the three input
number densities from cm⁻³ to m⁻³ and uses the sample volume to store
counts. The surface builder uses the same material density independently.

```python
import numpy as np
import particula as par

radius_nm = np.array([100, 200, 300], dtype=np.float64)
concentration_cm3 = np.array([1e2, 1e3, 1e4], dtype=np.float64)
radius_m = radius_nm * 1e-9
density_kg_m3 = 2.5 * 1000.0
masses = (4.0 / 3.0 * np.pi * radius_m**3 * density_kg_m3)[:, None]

# Class construction creates a builder; chained methods return that builder.
particles = (
    par.particles.ParticleDataBuilder()
    .set_distribution_type("discrete")
    .set_masses(masses, "kg")
    .set_number_density(concentration_cm3, "1/cm^3")
    .set_density(np.array([2.5]), "g/cm^3")
    .set_charge(np.zeros(3))
    .set_volume(1.0, "m^3")
    .build()
)

# Physical strategies belong to a process configuration, not ParticleData.
surface = (
    par.particles.SurfaceStrategyMassBuilder()
    .set_surface_tension(0.072, "N/m")
    .set_density(2.5, "g/cm^3")
    .build()
)

print("Per-particle species mass [kg]:", particles.masses)
print("Radius [m]:", particles.radii)
print("Counts per bin:", particles.population)
print("Species mass density [kg/m³]:", particles.species_mass_density)
```

The radii should be 100, 200 and 300 nm. The 1 m³ box holds
10⁸, 10⁹ and 10¹⁰ particles in the three bins. Change the volume to
`.set_volume(0.25, "m^3")` and run the block again. Each count falls to a quarter of its
original value. The radii and species mass density (about 2.91 × 10⁻⁶ kg/m³)
stay the same because the input densities stayed fixed.

`particles.masses` exposes writable stored data. `particles.radii` and
`particles.species_mass_density` return freshly derived arrays.

For process construction and validated replacement, see the
[native migration guide](../../guide/migration/v0.3.0/index.md).

---

## Further Information

### YouTube videos

- Firebase's video on [Design Patterns](https://www.youtube.com/watch?v=tv-_1er1mWI) – a great introduction to the most common patterns.
- CodeAesthetic: [Abstraction](https://youtu.be/rQlMtztiAoA?si=6TDwFUwg4eW1fBGf), [Naming](https://youtu.be/-J3wNP6u5YU?si=TJhsetZA-9u6rhjK), [The Flaws of Inheritance](https://youtu.be/hxGOiiR9ZKg?si=1ylStcpG8sfMze2z).
- ThePrimeagen's: [8 Design Patterns](https://www.youtube.com/watch?v=ZfG8BSTX0Lw), [Why Python](https://youtu.be/8D7FZoQ-z20?si=FdjNVtkhJImK9zHJ).

### Reading

- The [WARMED principle](warmed-principle.md) – Particula's philosophy for writing readable, swap‑friendly scientific code.
- [Object‑Oriented Patterns](https://refactoring.guru/design-patterns) – an expanded overview of design patterns in general.
- [Design Patterns: Elements of Reusable Object‑Oriented Software](https://www.oreilly.com/library/view/design-patterns-elements/0201633612/) – the classic book by Gamma et al. (1994).

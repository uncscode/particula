# particula.dynamics.chemistry.catalog.evidence

*module*

Screen source evidence independently of the first export diagnostic.

These checks inspect listed terms and provisional dependencies only. The
offline catalog assessment shares the same screen and pinned source notes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L1-L1)

## particula.dynamics.chemistry.catalog.evidence.DIVISION

*attribute* · *module attribute*

```python
DIVISION = 'forward rate divided by the listed quantity'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L203-L203)

## particula.dynamics.chemistry.catalog.evidence.E3SM_COMMENTS

*attribute* · *module attribute*

```python
E3SM_COMMENTS = {'uci1': ('174, 177-182', QUENCHING + ' with conflicting temperature signs'), 'uci2': ('177-182', QUENCHING), 'uci3': ('177-182', QUENCHING), 'uci4': ('199', 'water enhancement'), 'uci5': ('201', 'water enhancement'), 'uci6': ('213-215', 'custom coefficients in llnl_O1D_to_2OH_adj.F90'), 'uci7': ('221', DIVISION), 'uci8': ('223', DIVISION), 'uci9': ('225', DIVISION)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L204-L214)

## particula.dynamics.chemistry.catalog.evidence.E3SM_MECHANISM

*attribute* · *module attribute*

```python
E3SM_MECHANISM = {'url': 'https://raw.githubusercontent.com/E3SM-Project/E3SM/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/chem_mech.in', 'sha256': '88b6ede893374e17da718e56d1cc8f2a0b20e1dec1e6c0a611d184bab6e37514'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L193-L201)

## particula.dynamics.chemistry.catalog.evidence.E3SM_SNAPSHOT

*attribute* · *module attribute*

```python
E3SM_SNAPSHOT = 'e3sm:chemUCI-Linoz-v3@79287857e06646c5359ef65103296085845bd1c1e44a291627508dbee24e2b23:catalog@22157d9d64456a6f279f4bcd39f4680724fa2a9436ffa3839d3bafd32f04e018'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L188-L192)

## particula.dynamics.chemistry.catalog.evidence.EXCHANGE

*attribute* · *module attribute*

```python
EXCHANGE = 'Convert signed molecular tendencies from verified host units to mol/m³/s using density and the dry or moist air basis as needed. Preserve explicit lumped bases. Native gas columns use kg/m³.'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L109-L113)

## particula.dynamics.chemistry.catalog.evidence.FAMILY_INPUTS

*attribute* · *module attribute*

```python
FAMILY_INPUTS = {'default': 'Box owner supplies gas kg/m³, masses kg/mol and measured or prescribed T (K).', 'oxygen_only': 'Box owner justifies closure and supplies evolving O2 (kg/m³) with the other gas columns.', 'budget': 'Host scientist traces source and boundary terms. ' + EXCHANGE, 'open': 'Curator recovers missing sides from host equations. ' + EXCHANGE, 'expression': 'Kineticist checks companion definitions and pool concentrations in the source rate basis.', 'photolysis': 'Check for a diagnostic conflict first. For confirmed branches obtain J (1/s) from a measurement or radiation model.', 'identity': 'Curator checks species, kg/mol or host pool basis. For paired M verify collider concentration and kinetics with the host.', 'CAMx rate': 'Match deck type and concentration/time units to the host rate routine. Check each parameter there.', 'orders': 'Host scientist maps kinetic orders to the rate deck and supplies fixed concentrations in its units.', 'CMAQ rate': 'Recover operator, referenced rates and dimensions from the CMAQ mechanism and driver.', 'reservoir': 'Box owner supplies measured or modeled fixed concentrations in verified host units and tracks replenishment or removal. ' + EXCHANGE, 'yield': 'Host scientist checks product coefficients against source molecular, carbon or mass yields.', 'falloff': 'Recover the host pressure law, efficiencies and collider number density [M] in source units. Derive density from measured T (K) and pressure (Pa) where justified.', 'routine': 'Host developer verifies arguments, output units and reference tendencies against the source routine.', 'listing': 'Curator matches numbered stoichiometry and switches to the deck. Deck units cannot identify species.', 'aging': 'Host supplies bin inventory, OH (ppm), exposure (h) and aging coefficient (1/ppm/h). Check yield basis.', 'SOAP': 'Host supplies precursor and oxidant profiles, NOx interpolation and density scaling for raw ppm/ppm yields.', 'annotation': 'Curator verifies KPP comments against active equations, fixed fields and host concentration units.'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L114-L184)

## particula.dynamics.chemistry.catalog.evidence.QUENCHING

*attribute* · *module attribute*

```python
QUENCHING = 'J(jo1d) scaling and quenching by N2, O2 and H2O'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L202-L202)

## particula.dynamics.chemistry.catalog.evidence.ROUTES

*attribute* · *module attribute*

```python
ROUTES = {'source equation requires an external material budget': ('budget', 'host scientist', 'trace omitted pools and signed exchanges'), 'requires source rate expression or forcing': ('expression', 'kineticist', 'resolve operators, pools and forcing'), 'requires a source photolysis frequency': ('photolysis', 'radiation scientist', 'map branch J and verify budgets'), 'unmapped molecular identity': ('identity', 'curator', 'verify species or define lumped pool'), 'requires CAMx compound or host-defined rate': ('CAMx rate', 'host developer', 'match deck type to rate routine'), 'requires host kinetic orders or fixed reservoirs': ('orders', 'host scientist', 'reconcile orders and fixed inventory'), 'requires a different reaction order or an open budget': ('open', 'host scientist', 'recover missing side or document boundary'), 'requires CMAQ special rate operator': ('CMAQ rate', 'host developer', 'recover operator and dependencies'), 'requires a prescribed reservoir': ('reservoir', 'box owner', 'supply reservoir history and exchange'), 'requires fractional or diagnostic stoichiometry': ('yield', 'host scientist', 'establish yield basis and conservation'), 'requires source falloff or compound rate law': ('falloff', 'kineticist', 'recover host law and collider dependencies'), 'requires a host-defined rate routine': ('routine', 'host developer', 'trace source routine and input units'), 'requires matching CAMx stoichiometry listing': ('listing', 'curator', 'obtain matching numbered stoichiometry'), 'requires SOAP bin inventory and prescribed OH exposure': ('aging', 'aerosol scientist', 'resolve bins, host rate and OH history'), 'requires prescribed oxidants and NOx-dependent SOAP yields': ('SOAP', 'aerosol scientist', 'supply oxidants, yields and density map'), 'requires review of implicit species in KPP annotation': ('annotation', 'curator', 'resolve implicit species against host')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L27-L108)

## particula.dynamics.chemistry.catalog.evidence._input_evidence

*function*

```python
def _input_evidence(record)
```

Retain deck and SOAP inputs even without a simple rate model.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L267-L283)

## particula.dynamics.chemistry.catalog.evidence._material

*function*

```python
def _material(record, paired)
```

Signed atoms per source extent, excluding photons, before closure.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L238-L264)

## particula.dynamics.chemistry.catalog.evidence._paired_collider

*function*

```python
def _paired_collider(record)
```

Only cancel an identical bare fixed M in the listed atom ledger.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L217-L227)

## particula.dynamics.chemistry.catalog.evidence._rate_review

*function*

```python
def _rate_review(record, text, digest=None)
```

Flag ambiguous source evidence without changing the pinned denial.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L286-L331)

## particula.dynamics.chemistry.catalog.evidence._residual

*function*

```python
def _residual(value)
```

Preserve overflow for the per-channel diagnostic.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L230-L235)

## particula.dynamics.chemistry.catalog.evidence._screen

*function*

```python
def _screen(record, *, digest=None)
```

Scan explicit dependencies without evaluating or repairing a rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/evidence.py#L334-L396)

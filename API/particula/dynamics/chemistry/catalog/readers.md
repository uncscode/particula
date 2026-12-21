# particula.dynamics.chemistry.catalog.readers

*module*

Read source mechanisms as data; preserve source expressions and locations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L1-L1)

## particula.dynamics.chemistry.catalog.readers.NUMBER

*attribute* · *module attribute*

```python
NUMBER = '[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eEdD][+-]?\\d+)?'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L9-L9)

## particula.dynamics.chemistry.catalog.readers.SOURCES

*attribute* · *module attribute*

```python
SOURCES = ('waccm', 'e3sm', 'mcm', 'wrf-chem', 'cmaq', 'camx', 'pmcamx')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L10-L10)

## particula.dynamics.chemistry.catalog.readers._KPP_COMMENTS

*attribute* · *module attribute*

```python
_KPP_COMMENTS = re.compile('\\{[^}]*\\}|//[^\\n]*|![^\\n]*')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L318-L318)

## particula.dynamics.chemistry.catalog.readers._KPP_SECTION

*attribute* · *module attribute*

```python
_KPP_SECTION = re.compile('^[ \\t]*#(\\w+)\\b', re.M)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L319-L319)

## particula.dynamics.chemistry.catalog.readers._PREFACTOR_UNITS

*attribute* · *module attribute*

```python
_PREFACTOR_UNITS = {('molecule/cm^3', 's'): {1: '1/s', 2: 'cm^3/molecule/s', 3: 'cm^6/molecule^2/s'}, ('ppm', 'min'): {1: '1/min', 2: '1/ppm/min', 3: '1/ppm^2/min'}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L12-L19)

## particula.dynamics.chemistry.catalog.readers._RATE_FORMULA

*attribute* · *module attribute*

```python
_RATE_FORMULA = 'A * (T/Tref)**b * exp(C/T)'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L11-L11)

## particula.dynamics.chemistry.catalog.readers.Entry

*class* · *dataclass*

```python
class Entry
```

One source channel; kinetics are (A, C, b, Tref) for exp(C/T).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L69-L90)

### particula.dynamics.chemistry.catalog.readers.Entry.equation

*attribute* · *instance attribute*

```python
equation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L75-L75)

### particula.dynamics.chemistry.catalog.readers.Entry.expression

*attribute* · *instance attribute*

```python
expression: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L76-L76)

### particula.dynamics.chemistry.catalog.readers.Entry.kinetics

*attribute* · *instance attribute*

```python
kinetics: tuple | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L79-L79)

### particula.dynamics.chemistry.catalog.readers.Entry.label

*attribute* · *instance attribute*

```python
label: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L73-L73)

### particula.dynamics.chemistry.catalog.readers.Entry.line

*attribute* · *instance attribute*

```python
line: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L74-L74)

### particula.dynamics.chemistry.catalog.readers.Entry.metadata

*attribute* · *class attribute* · *instance attribute*

```python
metadata: dict = field(default_factory=dict)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L81-L81)

### particula.dynamics.chemistry.catalog.readers.Entry.products

*attribute* · *instance attribute*

```python
products: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L78-L78)

### particula.dynamics.chemistry.catalog.readers.Entry.reactants

*attribute* · *instance attribute*

```python
reactants: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L77-L77)

### particula.dynamics.chemistry.catalog.readers.Entry.reason

*attribute* · *class attribute* · *instance attribute*

```python
reason: str = ''
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L80-L80)

### particula.dynamics.chemistry.catalog.readers.Entry.__init__

*method*

```python
def __init__(label: str, line: int, equation: str, expression: str, reactants: dict, products: dict, kinetics: tuple | None, reason: str = '', metadata: dict = dict()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L0-L0)

### particula.dynamics.chemistry.catalog.readers.Entry.record

*method*

```python
def record()
```

Return a JSON-compatible source record.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L83-L90)

## particula.dynamics.chemistry.catalog.readers._cmaq_equations

*function*

```python
def _cmaq_equations(text)
```

Yield labeled semicolon-terminated statements, and continuations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L234-L264)

## particula.dynamics.chemistry.catalog.readers._corroborated_rate_model

*function*

```python
def _corroborated_rate_model(model, kinetics, reactants, metadata)
```

Require the reader's own convention before inferring source inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L116-L129)

## particula.dynamics.chemistry.catalog.readers._expression

*function*

```python
def _expression(rate, source)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L267-L291)

## particula.dynamics.chemistry.catalog.readers._finite_number

*function*

```python
def _finite_number(value)
```

Accept finite source numbers without coercing booleans or strings.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L22-L28)

## particula.dynamics.chemistry.catalog.readers._fixed_species

*function*

```python
def _fixed_species(source, clean, companions)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L441-L468)

## particula.dynamics.chemistry.catalog.readers._kpp_equations

*function*

```python
def _kpp_equations(text, clean, source)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L335-L387)

## particula.dynamics.chemistry.catalog.readers._kpp_sections

*function*

```python
def _kpp_sections(clean)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L328-L332)

## particula.dynamics.chemistry.catalog.readers._kpp_settings

*function*

```python
def _kpp_settings(content, fixed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L417-L438)

## particula.dynamics.chemistry.catalog.readers._kpp_text

*function*

```python
def _kpp_text(text)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L322-L325)

## particula.dynamics.chemistry.catalog.readers._mcm_elements

*function*

```python
def _mcm_elements(text)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L398-L414)

## particula.dynamics.chemistry.catalog.readers._mcm_rates

*function*

```python
def _mcm_rates(companions)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L294-L303)

## particula.dynamics.chemistry.catalog.readers._mozart_rate

*function*

```python
def _mozart_rate(section, rate)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L179-L191)

## particula.dynamics.chemistry.catalog.readers._rate_model

*function*

```python
def _rate_model(kinetics, reactants, metadata)
```

Describe the source tuple before conversion to a native rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L93-L113)

## particula.dynamics.chemistry.catalog.readers._resolve

*function*

```python
def _resolve(rate, source, definitions)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L306-L315)

## particula.dynamics.chemistry.catalog.readers._terms

*function*

```python
def _terms(side)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L137-L152)

## particula.dynamics.chemistry.catalog.readers._valid_kinetics

*function*

```python
def _valid_kinetics(kinetics)
```

Check the source tuple without changing precision or interpreting A.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L31-L37)

## particula.dynamics.chemistry.catalog.readers._valid_rate_metadata

*function*

```python
def _valid_rate_metadata(meta)
```

Allow omitted deck units where the reader supplies its defaults.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L49-L53)

## particula.dynamics.chemistry.catalog.readers._valid_rate_model

*function*

```python
def _valid_rate_model(model)
```

Check the reader's description before using it as evidence.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L56-L66)

## particula.dynamics.chemistry.catalog.readers._valid_rate_units

*function*

```python
def _valid_rate_units(units)
```

Unknown deck units are recorded as a pair of nulls.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L40-L46)

## particula.dynamics.chemistry.catalog.readers.channel

*function*

```python
def channel(label, line, equation, rate, kinetics=None, reason='', **metadata)
```

Keep the original equation even when its terms need a new dialect.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L155-L176)

## particula.dynamics.chemistry.catalog.readers.labeled

*function*

```python
def labeled(text, source, companions=())
```

Read York/WRF KPP equations or CMAQ MECHDEF in molecular units.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L471-L502)

## particula.dynamics.chemistry.catalog.readers.mozart

*function*

```python
def mozart(text)
```

Read MOZART preprocessor photolysis, kinetic and fixed-species blocks.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L194-L231)

## particula.dynamics.chemistry.catalog.readers.number

*function*

```python
def number(value)
```

Convert atmospheric-model Fortran numeric literals.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L132-L134)

## particula.dynamics.chemistry.catalog.readers.ro2_members

*function*

```python
def ro2_members(text)
```

Read the explicit KPP radical pool and its continuation lines.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/readers.py#L390-L395)

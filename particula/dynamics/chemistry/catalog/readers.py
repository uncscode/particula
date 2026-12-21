"""Read source mechanisms as data; preserve source expressions and locations."""

import hashlib
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?"
SOURCES = ("waccm", "e3sm", "mcm", "wrf-chem", "cmaq", "camx", "pmcamx")
_RATE_FORMULA = "A * (T/Tref)**b * exp(C/T)"
_PREFACTOR_UNITS = {
    ("molecule/cm^3", "s"): {
        1: "1/s",
        2: "cm^3/molecule/s",
        3: "cm^6/molecule^2/s",
    },
    ("ppm", "min"): {1: "1/min", 2: "1/ppm/min", 3: "1/ppm^2/min"},
}


def _finite_number(value):
    """Accept finite source numbers without coercing booleans or strings."""
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        # JSON integers can exceed the finite range of a solver parameter.
        return False


def _valid_kinetics(kinetics):
    """Check the source tuple without changing precision or interpreting A."""
    return (
        isinstance(kinetics, (list, tuple))
        and len(kinetics) == 4
        and all(map(_finite_number, kinetics))
    )


def _valid_rate_units(units):
    """Unknown deck units are recorded as a pair of nulls."""
    keys = {"concentration_unit", "time_unit"}
    if not isinstance(units, dict) or not keys.issubset(units):
        return False
    pair = units["concentration_unit"], units["time_unit"]
    return pair == (None, None) or all(isinstance(v, str) and v for v in pair)


def _valid_rate_metadata(meta):
    """Allow omitted deck units where the reader supplies its defaults."""
    return "source_rate_units" not in meta or _valid_rate_units(
        meta["source_rate_units"]
    )


def _valid_rate_model(model):
    """Check the reader's description before using it as evidence."""
    return (
        _valid_rate_units(model)
        and model.get("temperature_unit") == "K"
        and model.get("formula") == _RATE_FORMULA
        and all(
            _finite_number(model.get(k))
            for k in ("order", "A", "C", "b", "Tref")
        )
    )


@dataclass
class Entry:
    """One source channel; kinetics are (A, C, b, Tref) for exp(C/T)."""

    label: str
    line: int
    equation: str
    expression: str
    reactants: dict
    products: dict
    kinetics: tuple | None
    reason: str = ""
    metadata: dict = field(default_factory=dict)

    def record(self):
        """Return a JSON-compatible source record."""
        record = asdict(self)
        if self.kinetics:
            record["rate_model"] = _rate_model(
                self.kinetics, self.reactants, self.metadata
            )
        return record


def _rate_model(kinetics, reactants, metadata):
    """Describe the source tuple before conversion to a native rate."""
    units = metadata.get("source_rate_units", {})
    if "kinetic_order" in metadata:
        order = metadata["kinetic_order"]
    else:
        try:
            order = sum(reactants.values())
        except OverflowError:
            # A large integer subtotal may overflow on the first float.
            return None
    if not _finite_number(order):
        return None
    return {
        "formula": _RATE_FORMULA,
        "temperature_unit": "K",
        "concentration_unit": units.get("concentration_unit", "molecule/cm^3"),
        "time_unit": units.get("time_unit", "s"),
        "order": order,
        **dict(zip(("A", "C", "b", "Tref"), kinetics, strict=True)),
    }


def _corroborated_rate_model(model, kinetics, reactants, metadata):
    """Require the reader's own convention before inferring source inputs."""
    if (
        not _valid_rate_model(model)
        or not _valid_kinetics(kinetics)
        or kinetics[3] <= 0
        or not _valid_rate_metadata(metadata)
    ):
        return False
    units = model["concentration_unit"], model["time_unit"]
    # Unknown deck units remain unknown. Mixed conventions have no reader.
    return (units == (None, None) or units in _PREFACTOR_UNITS) and (
        model == _rate_model(kinetics, reactants, metadata)
    )


def number(value):
    """Convert atmospheric-model Fortran numeric literals."""
    return float(value.lower().replace("d", "e"))


def _terms(side):
    terms: dict[str, float] = {}
    # Keep negative diagnostic coefficients, such as CRACMM's DELTA_C.
    side = re.sub(r"(?<=[\d.])([eEdD])\+(?=\d)", r"\1", side)
    for term in re.split(r"\s*\+\s*", re.sub(r"\s+-\s+", " + -", side)):
        if not term.strip():
            continue
        match = re.fullmatch(
            rf"(?:({NUMBER})(?:\s*\*\s*|\s+))?([A-Za-z][\w]*)",
            term.strip(),
        )
        if not match:
            raise ValueError(f"unrecognized species term {term!r}")
        coefficient, species = match.groups()
        terms[species] = terms.get(species, 0) + number(coefficient or "1")
    return terms


def channel(label, line, equation, rate, kinetics=None, reason="", **metadata):
    """Keep the original equation even when its terms need a new dialect."""
    try:
        plain = re.sub(r"\{[^{}]*\}", "", equation)
        if plain != equation:
            metadata["annotated_equation"] = True
        left, right = re.split(r"->|=", plain)
    except ValueError as exc:
        return Entry(
            label, line, equation, rate, {}, {}, kinetics, str(exc), metadata
        )
    sides = []
    for side in (left, right):
        try:
            sides.append(_terms(side))
        except ValueError as exc:
            sides.append({})
            reason = str(exc)
    lhs, rhs = sides
    return Entry(
        label, line, equation, rate, lhs, rhs, kinetics, reason, metadata
    )


def _mozart_rate(section, rate):
    kinetics = None
    issue = ""
    if section == "photolysis":
        issue = "requires a source photolysis frequency"
    elif re.fullmatch(rf"\s*{NUMBER}(?:\s*,\s*{NUMBER})?\s*", rate):
        vals = [number(x) for x in rate.split(",")]
        kinetics = (vals[0], vals[1] if len(vals) == 2 else 0, 0, 300)
    elif rate.strip():
        issue = "requires source falloff or compound rate law"
    else:
        issue = "requires a host-defined rate routine"
    return kinetics, issue


def mozart(text):
    """Read MOZART preprocessor photolysis, kinetic and fixed-species blocks."""
    section = ""
    fixed = set()
    for line, raw in enumerate(text.splitlines(), 1):
        row = raw.strip()
        if not row or row.startswith("*"):
            continue
        key = row.lower()
        if key in {"fixed", "reactions", "photolysis"}:
            section = key
        elif key.startswith("end "):
            section = ""
        elif section == "fixed":
            fixed.update(re.findall(r"[\w]+", row))
        elif section in {"reactions", "photolysis"}:
            match = re.fullmatch(r"\[([^\]]+)\]\s*(.*)", row)
            if not match:
                raise ValueError(
                    f"line {line}: expected a labeled MOZART channel"
                )
            tag, rest = match.groups()
            eq, _, rate = rest.partition(";")
            label = re.split(r"->|,|=", tag)[0].strip()
            kinetics, issue = _mozart_rate(section, rate)
            yield channel(
                label,
                line,
                eq.strip(),
                rate.strip(),
                kinetics,
                issue,
                source_tag=tag,
                fixed_species=sorted(fixed),
            )

    if section:
        raise ValueError(f"unterminated MOZART {section} block")


def _cmaq_equations(text):
    """Yield labeled semicolon-terminated statements, and continuations."""
    active = False
    found = False
    pending = ""
    first = 0
    for line, raw in enumerate(text.splitlines(), 1):
        row = raw.split("//")[0].split("!")[0].strip()
        if row == "REACTIONS[CM] =":
            active = True
            found = True
            continue
        if not active or not row:
            continue
        if row == "END MECH":
            break
        if not pending:
            first = line
        pending = (pending + " " + row).strip()
        while ";" in pending:
            statement, pending = pending.split(";", 1)
            m = re.fullmatch(r"<([^>]+)>\s*(.+?)\s*#\s*(.*)", statement.strip())
            if not m:
                raise ValueError(f"line {first}: invalid cmaq reaction")
            yield first, *m.groups()
            pending = pending.strip()
            first = line
    if not found or pending:
        raise ValueError(
            f"missing CMAQ reactions or unfinished reaction near line {first}"
        )


def _expression(rate, source):
    compact = re.sub(r"\s+|_dp", "", rate, flags=re.I)
    if re.fullmatch(NUMBER, compact):
        return (number(compact), 0, 0, 300)
    if source == "mcm":
        product = re.fullmatch(rf"({NUMBER})\*({NUMBER})", compact)
        if product:
            return (number(product[1]) * number(product[2]), 0, 0, 300)
        m = re.fullmatch(
            rf"({NUMBER})\*EXP\(({NUMBER})/TEMP\)(?:\*({NUMBER}))?",
            compact,
            re.I,
        )
        if m:
            a, c, branch = m.groups()
            return (number(a) * number(branch or "1"), number(c), 0, 300)
    if source == "wrf-chem":
        m = re.fullmatch(rf"ARR2\(({NUMBER}),({NUMBER}),TEMP\)", compact, re.I)
        if m:
            return (number(m[1]), -number(m[2]), 0, 300)
    if source == "cmaq":
        m = re.fullmatch(rf"({NUMBER})@({NUMBER})", compact)
        if m:
            return (number(m[1]), -number(m[2]), 0, 300)
    return None


def _mcm_rates(companions):
    # These two York distributions share the same unconditional rate routine.
    digest = "d98b98ebfc168de798ecdcd2da947438a440d9e0edf95d568436387fc68aa31f"
    for data in companions:
        if hashlib.sha256(data).hexdigest() != digest:
            continue
        return dict(
            re.findall(r"^    (K\w+) = ([^\r\n]+)", data.decode(), re.M)
        )
    return {}


def _resolve(rate, source, definitions):
    match = re.fullmatch(rf"(K\w+)(?:\s*\*\s*({NUMBER}))?", rate)
    if match and match[1] in definitions:
        expression = definitions[match[1]]
        kinetics = _expression(expression, "mcm")
        if kinetics:
            a, c, b, tref = kinetics
            kinetics = (a * number(match[2] or "1"), c, b, tref)
        return kinetics, {match[1]: expression}
    return _expression(rate, source), {}


_KPP_COMMENTS = re.compile(r"\{[^}]*\}|//[^\n]*|![^\n]*")
_KPP_SECTION = re.compile(r"^[ \t]*#(\w+)\b", re.M)


def _kpp_text(text):
    # Preserve offsets and source lines so WRF tags and equation annotations
    # can be recovered from the original text after finding active syntax.
    return _KPP_COMMENTS.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)


def _kpp_sections(clean):
    headings = list(_KPP_SECTION.finditer(clean))
    for i, match in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(clean)
        yield match[1].upper(), match.end(), end


def _kpp_equations(text, clean, source):
    found = False
    for section, start, end in _kpp_sections(clean):
        if section != "EQUATIONS":
            continue
        found = True
        line = 1 + clean.count("\n", 0, start)
        offset = start
        for terminator in re.compile(";").finditer(clean, start, end):
            stop = terminator.start()
            row = clean[offset:stop]
            body = len(row) - len(row.lstrip())
            if source == "wrf-chem":
                # WRF writes its tag as the last identifier in braces before
                # the first equation token. Earlier brace blocks are comments.
                tags = [
                    m
                    for m in _KPP_COMMENTS.finditer(text, offset, offset + body)
                    if re.fullmatch(r"\{[\w.-]+\}", m[0])
                ]
                tag = tags[-1] if tags else None
                label = tag[0][1:-1] if tag else ""
                tag_line = (
                    line + row.count("\n", 0, tag.start() - offset)
                    if tag
                    else line
                )
            else:
                m = re.match(r"<([^>]+)>", row[body:])
                tag_line = line + row.count("\n", 0, body)
                label = m[1] if m else ""
                if m:
                    body += m.end()
            colon = row.find(":", body)
            if not label or colon < 0:
                raise ValueError(f"line {tag_line}: invalid {source} reaction")
            original = text[offset + body : offset + colon]
            equation = _KPP_COMMENTS.sub(
                lambda m: m[0] if m[0].startswith("{") else "", original
            )
            equation = " ".join(
                s.strip() for s in equation.splitlines() if s.strip()
            )
            rate = " ".join(
                s.strip() for s in row[colon + 1 :].splitlines() if s.strip()
            )
            yield tag_line, label, equation, rate
            offset = terminator.end()
            line += row.count("\n")
        if clean[offset:end].strip():
            raise ValueError(f"unfinished reaction near line {line}")
    if not found:
        raise ValueError("missing '#EQUATIONS'")


def ro2_members(text):
    """Read the explicit KPP radical pool and its continuation lines."""
    preamble = _kpp_text(text).partition("#EQUATIONS")[0]
    logical_lines = re.sub(r"&\s*\n\s*&?", "", preamble)
    pool = re.search(r"^\s*RO2\s*=([^\n]*)", logical_lines, re.M | re.I)
    return sorted(set(re.findall(r"C\(ind_(\w+)\)", pool[1]))) if pool else []


def _mcm_elements(text):
    catalog = {}
    for section, start, end in _kpp_sections(text):
        if section != "DEFVAR":
            continue
        for name, formula in re.findall(
            r"\b(\w+)\s*=\s*([^;]+);", text[start:end]
        ):
            counts: Counter[str] = Counter()
            for term in formula.split("+"):
                atom = re.fullmatch(r"(\d*)([A-Z][a-z]?)", term.strip())
                if atom is None:
                    break
                counts[atom[2]] += int(atom[1] or "1")
            else:
                catalog[name] = dict(counts)
    return catalog


def _kpp_settings(content, fixed):
    local = {}
    for section, start, end in _kpp_sections(content):
        block = content[start:end]
        if section == "DEFFIX":
            fixed.update(re.findall(r"\b([A-Za-z]\w*)\s*=", block))
        if section not in {"SETVAR", "SETFIX"}:
            continue
        for item in block.split(";"):
            name = item.strip()
            if not name:
                continue
            if not re.fullmatch(r"[A-Za-z]\w*", name) or name.upper() in {
                "ALL_SPEC",
                "VAR_SPEC",
                "FIX_SPEC",
            }:
                raise ValueError(
                    f"unsupported KPP #{section} selector {name!r}"
                )
            local[name] = section == "SETFIX"
    return local


def _fixed_species(source, clean, companions):
    fixed = {"M", "N2", "O2"}
    if source == "cmaq":
        return fixed | {"H2", "CH4", "H2O"}
    if source == "wrf-chem":
        fixed.add("H2O")
    # Companion basenames are sorted for snapshot identity, so they do not
    # establish KPP include order. Reject order-dependent cross-file settings.
    settings: dict[str, bool] = {}
    for content in [
        clean,
        *(
            _kpp_text(data.decode("utf-8-sig"))
            for data in companions
            if re.search(rb"#(?:DEF|SET)(?:VAR|FIX)\b", data, re.I)
        ),
    ]:
        local = _kpp_settings(content, fixed)
        for name, prescribed in local.items():
            if name in settings and settings[name] != prescribed:
                raise ValueError(
                    f"ambiguous KPP reclassification across files: {name}"
                )
            settings[name] = prescribed
    fixed.update(name for name, prescribed in settings.items() if prescribed)
    return fixed.difference(
        name for name, prescribed in settings.items() if not prescribed
    )


def labeled(text, source, companions=()):
    """Read York/WRF KPP equations or CMAQ MECHDEF in molecular units."""
    clean = "" if source == "cmaq" else _kpp_text(text)
    elements = _mcm_elements(clean) if source == "mcm" else {}
    definitions = _mcm_rates(companions) if source == "mcm" else {}
    fixed = _fixed_species(source, clean, companions)
    equations = (
        _cmaq_equations(text)
        if source == "cmaq"
        else _kpp_equations(text, clean, source)
    )
    for line, label, equation, rate in equations:
        rate = rate.strip()
        kinetics, references = _resolve(rate, source, definitions)
        issue = "" if kinetics else "requires source rate expression or forcing"
        if "hv" in equation.lower() or "J(" in rate.upper() or "/<" in rate:
            issue = "requires a source photolysis frequency"
        clean_eq = equation.split("%")[0]
        entry = channel(label, line, clean_eq.strip(), rate, kinetics, issue)
        entry.equation = equation.strip()
        if references:
            entry.metadata["rate_definitions"] = references
        if "%" in equation:
            entry.reason = "requires CMAQ special rate operator"
        entry.metadata["fixed_species"] = sorted(fixed)
        if source == "mcm":
            entry.metadata["elements"] = {
                name: elements[name]
                for name in set(entry.reactants) | set(entry.products)
                if name in elements
            }
        yield entry

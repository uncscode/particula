"""Check library docstring references and run standalone API examples."""

import ast
import inspect
import re
from operator import attrgetter
from pathlib import Path
from textwrap import dedent

import particula as par
import pytest
from particula.dynamics.coagulation.turbulent_dns_kernel import (
    get_psi_ao2008,
    get_radial_relative_velocity_ao2008,
    get_radial_relative_velocity_dz2002,
)
from particula.util.machine_limit import get_safe_power


@pytest.mark.parametrize(
    ("function", "count"),
    [
        (par.particles.get_solute_volume_from_kappa, 1),
        (par.particles.get_water_volume_from_kappa, 1),
        (par.particles.get_kappa_from_volumes, 1),
        (par.particles.get_water_volume_in_mixture, 1),
        (par.particles.get_mass_fractions_from_moles, 2),
        (par.particles.get_pdf_distribution_in_pmf, 1),
        (par.particles.get_kelvin_term, 1),
        (par.dynamics.get_mass_transfer_rate, 2),
        (par.dynamics.get_radius_transfer_rate, 2),
        (par.util.get_arbitrary_round, 1),
        (par.util.get_coerced_type, 2),
        (par.util.get_dict_from_list, 1),
        (par.util.get_values_of_dict, 1),
        (par.util.get_shape_check, 1),
        (par.util.get_unit_conversion, 2),
        (par.util.get_safe_exp, 1),
        (par.util.get_safe_log10, 1),
        (get_safe_power, 1),
        (par.util.get_effective_refractive_index, 1),
        (get_psi_ao2008, 1),
        (get_radial_relative_velocity_dz2002, 1),
        (get_radial_relative_velocity_ao2008, 1),
    ],
)
def test_standalone_examples(function, count, capsys):
    """Each fence supplies its own imports and reproduces its output."""
    if function is par.util.get_unit_conversion:
        pytest.importorskip("pint")
    blocks = re.findall(
        r"``` *py(?:thon)?\b[^\n]*\n(.*?)```",
        inspect.getdoc(function),
        re.DOTALL,
    )
    assert len(blocks) == count
    for block in blocks:
        code = dedent(block)
        expected = re.findall(r"^# Output: (.+)$", code, re.MULTILINE)
        exec(code, {})  # noqa: S102 - only the selected library docstrings
        assert capsys.readouterr().out.splitlines() == expected


def test_docstring_particula_references():
    """Resolve dotted par names without executing arbitrary examples."""
    missing = []
    package = Path(par.__file__).parent
    owners = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for path in package.rglob("*.py"):
        relative = path.relative_to(package)
        if "tests" in relative.parts or relative.parts[0] == "docs":
            continue
        source = path.read_text(encoding="utf-8")
        if "par." not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, owners):
                continue
            doc = ast.get_docstring(node) or ""
            for name in re.findall(r"\bpar\.([a-zA-Z_]\w*(?:\.\w+)*)", doc):
                try:
                    attrgetter(name)(par)
                except AttributeError:
                    missing.append(f"{relative}: par.{name}")
    assert not missing, missing

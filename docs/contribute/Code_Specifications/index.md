# Code Specifications

This document provides a concise overview of repository-wide coding and
documentation standards. It serves as the single entry-point for newcomers and
quick reference for experienced contributors.

## Folder Structure Quick Reference

- `particula/` — main source code
  - `particula/...tests/` — tests are located as close to the relevant code as possible, in a `tests/` folder.
- `docs/` — documentation and specifications

A stable directory layout keeps import paths constant across refactors,
reducing churn in downstream notebooks and published papers.

## High-Level Principles

- Prioritize readability and maintainability.
- Ensure testability and type-safety.
- Write docstrings and examples that are LLM-friendly (clear, explicit, consistent).
- Prefer code explicitness over cleverness.

### Why these principles?

Particula’s goal is to **enable rapid, verifiable scientific iteration**.  
Readable code invites review; maintainable code survives graduate‑student
turnover; testable and type‑safe code lets us refactor with confidence.  
Finally, being LLM‑friendly acknowledges that many contributors—including the
project itself—will leverage AI tooling.  Clear, explicit patterns dramatically
improve the quality of the machine suggestions we receive.

### The WARMED Principles

| Letter | Focus | One-line guideline |
|--------|-------|--------------------|
| **W** | **Writing** | Write code that is direct, minimal, and fits the problem. |
| **A** | **Agreeing** | Discuss and settle on _how_ a feature is implemented **before** merging. |
| **R** | **Reading** | Code and variable names must explain themselves; comments/docstring fill the gaps, not the voids. |
| **M** | **Modifying** | Any competent dev should be able to extend or swap a component in minutes. |
| **E** | **Executing** | Favor vectorization and avoid hidden `for` loops. |
| **D** | **Debugging** | Fail fast with helpful messages and provide deterministic tests. |

These six commitments underpin every rule that follows.  Each subsequent
section calls out its relevant **WARMED** letter(s) so readers can see
how an individual guideline maps back to the overall developer experience.

## Naming Conventions
_Focus: **R / M** — descriptive names ease reading and future extension._

- **Functions:**  
  Use `get_<quantity>` or, for functions with that use system state [e.g., standard temperature and pressure], use 
  `get_<quantity>[_via_system_state]`.
- **Classes:**  
  Use `<Descriptor><PatternName>`, e.g., `TurbulentShearCoagulationStrategy`.
- **Constants:**  
  Use `ALL_CAPS`.
- **Private:**  
  Use `_leading_underscore` for private members.


_Rationale:_ Descriptive, structured names act as **self‑healing
documentation**.  Prefixes like `get_` signal a side‑effect‑free accessor,
while the `<Descriptor><PatternName>` template exposes the design pattern in
play (e.g., *Strategy*, *Builder*).  These conventions help human reviewers,
 and language models infer intent without digging into the
implementation.

## Docstring Style

Use Google-style sections and the project's 80-character line length.
Start with what the caller can do. Keep types in the signature and
describe physical units, array axes and accepted ranges in `Args:`.

- For a [function](Details/Function_docstring_format.md), explain the
  result and shape in `Returns:` and the conditions that raise errors in
  `Raises:`. Check the example against an independent value.
- For a [class](Details/Class_docstring_format.md), distinguish construction
  inputs from public attributes. Say which methods modify a supplied object
  and what the caller gets back.

Include relevant examples and cite the primary source for a model. Keep
long derivations in [Theory](../Feature_Workflow/Details/Add_Theory.md).

## Code Style Guidelines

Use the Ruff version installed by [contributor setup](../setup.md).
From the repository root, run the same read-only checks as the lint
workflow. This checkout enables fixes by default, so keep `--no-fix`
when inspecting a patch.

```bash
ruff check --no-fix particula/ examples_tests/ scripts/ _particula_build.py particula_docs.py
ruff format particula/ examples_tests/ scripts/ _particula_build.py particula_docs.py --check
```

The first command reports lint violations. The second lists files that
would change under formatting. To format just the file you edited, pass
its path to `ruff format` without `--check`, inspect `git diff`, then
repeat both checks. Use [the test guide](../Feature_Workflow/Details/Add_Unit_Test.md)
to check the behavior separately.

## Git Repository

See [Linear Git Repository](Details/Linear_Git_Repository.md) for updating
a branch and checking which commits will appear in the pull request.

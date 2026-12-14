# Contributor Setup

Work from your own clone so you can edit Particula, run tests against those
edits and push a branch to your fork. If you only want to run a study,
choose an [installation profile](../guide/getting-started/installation/index.md).

## Before you clone

You need a GitHub account, [Git](https://git-scm.com/downloads) and
[uv](https://docs.astral.sh/uv/getting-started/installation/). Open a new
terminal after installation and check that it can find both commands.

```bash
git --version
uv --version
```

Both commands should print version numbers. If the shell cannot find
`uv`, check the installer's instructions for adding it to your path, then
reopen the terminal and try again. You can also use the
[pip or Conda setup](CONTRIBUTING.md#2-setup-for-new-contributors).

## Fork the repository on GitHub

Choose **Fork** on [uncscode/particula](https://github.com/uncscode/particula).
Check that the new repository appears under your GitHub account. You will
push changes there and propose them to the original project.

## Get the code on your computer

Copy the HTTPS URL from **Code** on your fork. In a terminal, replace
`YOUR-USERNAME` with your account name and run these commands from the
directory where you keep projects.

```bash
git clone https://github.com/YOUR-USERNAME/particula.git
cd particula
```

With [GitHub Desktop](https://desktop.github.com/), use **File → Clone
repository → URL** instead. Paste the fork URL, clone it and open a
terminal in the cloned folder. In either case, `git remote -v` should
show your fork as `origin`. Look for `pyproject.toml` in this directory.

## Set Up a Development Environment (`.venv`)

Create the environment once in the checkout root. The editable install
makes your source changes available the next time Python starts.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev,full,gpu,thermo]"
uv pip check --python .venv
```

Wait for the compatibility check to pass. The `dev` extra supplies test
tools, `full` adds research and data providers, `gpu` adds Warp for test
collection and `thermo` adds property lookups. CUDA tests need compatible
hardware. For site builds, use the
[documentation environment](documentation.md#check-the-change).

Check the installation with the same environment. These commands work
without activating it.

```bash
uv run --no-project --python .venv python -m pytest particula/tests/import_test.py -q
uv run --no-project --python .venv python -I -m particula_docs
```

The `-I` flag keeps the current folder off the import path, so running
from the checkout cannot mask a missing install. The import tests should
pass and the last line should point to the
`docs` directory in your clone. For the shorter `python` commands in the
other contributor guides, [activate this environment](../guide/getting-started/installation/pip.md#create-and-activate-the-environment)
in each new terminal. Select the same interpreter in your editor.

## Development Workflow: Branch, Code, Commit, PR

Follow [GitHub Flow](CONTRIBUTING.md#3-github-flow) to start a branch from
the project's current `main` before editing. Check the branch name with
`git status -sb`.

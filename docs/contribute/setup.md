# Contributor Setup

*Developer Setup Step‑by‑Step*
---

This guide is a ground‑up walkthrough for first‑time contributors.  
You will fork Particula on GitHub (or GitHub Desktop), clone it locally,
create a private Python environment, install the package in editable
mode, and learn the branch → code → commit → PR cycle.

Interested in contributing to the Particula project? This section explains how to set up a development environment and the workflow for contributing changes. We assume you have a GitHub account and Git installed (see the [Beginner Setup](../guide/getting-started/installation/new-to-python.md) if not). Following these steps will allow you to run the latest development version of Particula and prepare your contributions for a pull request.

## Fork the repository on GitHub

First, **fork the Particula repository** to your own GitHub account. Forking creates your personal copy of the project:

- Visit the Particula GitHub repo: **<https://github.com/uncscode/particula>**.  
- Click the **“Fork”** button in the top-right corner of the page.  
- GitHub will create a fork under your account (e.g., `github.com/<your-username>/particula`).

*(If you’re new to forking, see GitHub’s guide on how to fork a repository for more details.)*

## Get the code on your computer

Choose **one** of the two methods below.

**A. Git (command‑line)**  
1. Open a terminal and move to the folder where you keep projects.  
2. Clone your fork (replace `<your-username>`):  
   ```bash
   git clone https://github.com/<your-username>/particula.git
   ```  
3. Change into the project directory:  
   ```bash
   cd particula
   ```

**B. GitHub Desktop (GUI)**  
1. Install GitHub Desktop from <https://desktop.github.com/>.  
2. File → Clone repository… → URL tab → paste  
   `https://github.com/<your-username>/particula.git`.  
3. Click **Clone**; GitHub Desktop puts the files on disk and lets you open the
   folder in your code editor.

Either path leaves you with a `particula/` folder containing the source code.

## Set Up a Development Environment (`.venv`)

From the checkout root, create the environment and install the development
and tutorial dependencies into it. The editable install makes changes to the
checkout available the next time Python starts.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev,full,gpu,thermo]"
uv run --no-project --python .venv python -m pytest particula/tests/import_test.py -q
```

The last command exercises the package imports with the checkout’s Python.
The full source suites need scientific dependencies as well as `dev` tools.
Here `full` supplies research and provider packages, `gpu` supplies Warp for
kernel tests, and `thermo` supplies property lookups and pulls in pandas.
A CUDA run requires a compatible NVIDIA device. For documentation refreshes,
use the [site environment](documentation.md#check-the-change) with its
pinned tools. The [research setup](../guide/getting-started/installation/index.md)
runs ordinary study scripts without installing a notebook kernel.

For interactive work, select this environment in your editor. See the
[installation guide](../guide/getting-started/installation/pip.md) for
shell-specific activation commands.

## Development Workflow: Branch, Code, Commit, PR

You are now ready to create a **feature branch**, write code, commit, push,
and open a pull request.

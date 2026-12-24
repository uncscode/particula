---
description: Install Particula Helper in Meta’s Muse Code CLI from GitHub or a downloaded ZIP, check the enabled skills and refresh the plugin.
---

# Set up Particula Helper for Muse Code

Use the [Muse Code CLI](https://dev.meta.ai/docs/muse-code) in your terminal.
Choose one installation method. The Particula Python package installs separately.

## Install from GitHub

Add the Particula marketplace and install Helper.

```bash
muse plugins marketplace add particula uncscode/particula
muse plugins install particula-helper@particula
```

Muse Code may report `multiple-manifests` and `agent-overlay-inactive`
because the repository also contains Claude and Codex manifests. Muse Code
loads the shared `plugin.json`. Check the enabled skills below.

## Install from a ZIP

For a fixed build, choose a [download](reference.md#packages-after-every-main-merge)
that includes `particula-helper-muse.zip`. Extract it into a new folder named
`particula-helper`. From its parent directory, validate and install the folder.

```bash
muse plugins validate ./particula-helper
muse plugins install ./particula-helper
```

## Check the installation

List the enabled plugin skills and look for
`plugin:particula-helper:particula-setup`.

```bash
muse skills list --source plugin --enabled-only
```

Try this prompt in a new Muse Code session in your project.

> Use particula-setup to check my existing Python environment and tell me
> whether I can run the CPU condensation example.

If you need the [bundled scripts](reference.md#manual-condensation-walkthrough),
run `muse plugins inspect particula-helper --json`. The `record.cache_path`
field gives the installed folder containing `scripts/`.

## Update a GitHub installation

[Refresh the marketplace](https://meta-models.github.io/muse-code-sdk/1.4/guides/plugins/concepts/marketplaces-and-updates/)
and then update the installed plugin. Start a new session to load the changes.

```bash
muse plugins marketplace update particula
muse plugins update particula-helper
```

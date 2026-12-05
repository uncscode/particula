---
description: Install Particula Helper for Google Antigravity from a checkout or release ZIP and verify that the CLI discovers its aerosol modeling skills.
---

# Set up Particula Helper for Google Antigravity

## Antigravity CLI

From the root of a Particula checkout containing Helper 0.3.17 or later, run:

```bash
agy plugin install ./plugins/particula-helper
```

For a standalone installation, download `particula-helper-antigravity.zip` from
the corresponding [Particula Helper release](https://github.com/uncscode/particula/releases).
Extract it into a new folder and install it using the path to that folder:

```bash
agy plugin install /absolute/path/to/extracted-particula-helper
```

After either installation, list the installed plugins:

```bash
agy plugin list --json
```

Look for `particula-helper` and its skills in the inventory. Start a new
conversation in your project and ask:

> Use particula-setup to check which Python environment this project uses.

See the [Antigravity plugin commands](https://antigravity.google/docs/cli/plugins/)
and the [shared first-run guide](index.md#try-it-in-your-project).

---
description: Install Particula Agent Skills for aerosol modeling. Choose setup instructions for your assistant or copy a prompt that asks it to install and verify the plugin.
---

# Install Particula Agent Skills

<a id="particula-helper-for-aerosol-modeling"></a>
<a id="agent-plugins"></a>
<a id="ai-assistants"></a>
<a id="agentic-plugins"></a>

Use your coding agent to build an aerosol simulation, analyze instrument data,
or compare a model run with measurements. Install the Particula Helper plugin
to add these skills. After installation, describe
your task and the assistant loads the relevant skills automatically.

## Choose your assistant

| Assistant | Installation guide |
| --- | --- |
| OpenAI | [Codex CLI](codex.md#codex-cli) · [Codex desktop or ChatGPT](codex.md#chatgpt-and-desktop-packages) |
| Claude | [Claude Code](claude.md#claude-code) · [Claude Desktop or Cowork](claude.md#desktop-and-cowork) |
| OpenCode | [OpenCode 2](opencode.md#native-opencode-2-package) |
| Google Antigravity | [Install with the Antigravity CLI](#google-antigravity) |

## Google Antigravity

From a Particula checkout containing Helper 0.3.17 or later, run:

```bash
agy plugin install ./plugins/particula-helper
agy plugin list --json
```

For a standalone installation, extract `particula-helper-antigravity.zip`
from the corresponding Particula Helper release into a new folder and pass
that folder to `agy plugin install`. Look for `particula-helper` and its skills
in the inventory. Start a new conversation and ask the agent to use
`particula-setup` to check your project's Python environment.
[Antigravity plugin commands](https://antigravity.google/docs/cli/plugins/).

## Ask your assistant to install it

Paste this into a chat with the assistant you want to use:

```text
Install Particula Agent Skills for this assistant using its official guide:
https://uncscode.github.io/particula/guide/agent-plugins/
Follow the instructions for this host and verify the plugin is available.
If I need to use a menu or start a new chat, tell me the exact next step.
```

<a id="start-with-your-existing-environment"></a>

## Try it in your project

Start a new chat in your project after installation. The plugin and the
Particula Python library install separately. To check your setup, ask:

> Which Python environment is this project using? Check whether Particula and
> plotting are available, and show me how to run a first aerosol simulation.

<a id="choose-a-science-skill"></a>
<a id="choose-an-archive-skill"></a>
<a id="find-documentation-from-an-assistant"></a>
<a id="report-a-suspected-error"></a>
<a id="create-or-improve-a-published-example"></a>
<a id="contribute-to-the-library"></a>

[Browse the skills and example tasks](skills.md).

<a id="manual-condensation-walkthrough"></a>
<a id="compatibility-and-limitations"></a>
<a id="versions-and-downloads"></a>
<a id="packages-after-every-main-merge"></a>
<a id="troubleshooting"></a>

[Find downloads, compatibility notes, and troubleshooting](reference.md).

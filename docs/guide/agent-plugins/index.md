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

Particula Helper 0.3.25 adds guidance for
[collecting and exporting method citations](../getting-started/recording-restart.md#cite-a-gas-viscosity-calculation).
Refresh or reinstall the plugin in your assistant and start a new session.
The Python library is installed separately. Use
[Particula 0.6.0 or later](../getting-started/installation/index.md#upgrade-from-050)
for the citation API.

## Choose your assistant

| Assistant | Installation guide |
| --- | --- |
| OpenAI | [Codex CLI](codex.md#codex-cli) · [Codex desktop or ChatGPT](codex.md#chatgpt-and-desktop-packages) |
| Claude | [Claude Code](claude.md#claude-code) · [Claude Desktop or Cowork](claude.md#desktop-and-cowork) |
| OpenCode | [OpenCode 2](opencode.md#native-opencode-2-package) |
| Meta | [Muse Code](muse.md) |
| <a id="google-antigravity"></a>Google Antigravity | [Antigravity CLI](antigravity.md#antigravity-cli) |

## Ask your assistant to install it

Paste this into a chat with the assistant you want to use:

```text
Install Particula Agent Skills for this assistant using its official guide:
https://particula.science/guide/agent-plugins/
Follow the instructions for this host and verify the plugin is available.
If I need to use a menu or start a new chat, tell me the exact next step.
```

<a id="start-with-your-existing-environment"></a>

## Try it in your project

Start a new chat in your project after installation. The plugin and the
Particula Python library install separately. To check your setup, ask:

> Which Python environment is this project using? Check whether Particula and
> plotting are available, and show me how to run a first aerosol simulation.

Keep any existing project constraints in your request. For a fresh project,
ask the assistant to check driver visibility before selecting a
[research profile](../getting-started/installation/index.md).
For a CPU study, you can explicitly ask to skip device checks. For CUDA,
ask for the [verified device and calculation result](reference.md#manual-condensation-walkthrough).

## Optional GitHub CLI sign-in

You can run simulations and draft feedback without a GitHub account. To
submit [Issues or Discussions](skills.md#share-feedback-with-researchers-and-developers)
from your terminal, install [GitHub CLI](https://cli.github.com/) and check
which account is active in the environment your assistant uses.

```sh
gh auth status --active --hostname github.com
```

If you're signed out, run this command yourself and follow the browser
prompts. Skip it if you're already using the right account.

```sh
gh auth login --hostname github.com --web
```

Repeat the status check to confirm the account. Keep passwords, tokens,
one-time codes and terminal output out of chat. If you skip sign-in or the
CLI lacks access, ask for copyable Markdown.

**Issues, Discussions, comments and attachments are public.** Signing in
does not authorize posting. Your assistant must show you the exact post,
destination and attachments and get your explicit approval each time.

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

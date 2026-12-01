# Writing for Particula

Lead with the scientific question or the task a reader came to do. Introduce
Particula as an open-source Python package for aerosol and cloud modeling.
Use **Particula Helper** for the agent plugin. In a first-use guide, describe
what a researcher can do with it, such as setting up a chamber simulation
with their coding assistant.

## Homepage and navigation

Use **Get Particula Helper** for the homepage’s primary action and link to
the [agent plugin guide](../docs/guide/agent-plugins/index.md). Keep the
headline “Small particles. Big questions.” Explain the science in the next
sentence. Elsewhere, name the destination or task in the link itself, such as
“Compare condensation models” or “Download the Python script.”

## Studies, captions, and talks

- Name the observable and its units. “Wet particle diameter (nm)” is more
  precise than “particle size.” Introduce an acronym at first use.
- Identify the reference. Say which curve comes from an instrument, a model,
  or an analytical solution. Give the condition or time window for a comparison.
- Tie each finding to the evidence. For example, “Both runs reproduce the
  measured peak within its uncertainty” requires a stated uncertainty and a
  named measurement. If two explanations fit, describe the observation that
  would distinguish them.
- In alt text, describe the relationship the figure communicates. In the
  caption, give the context, units, and source needed to interpret it.

## Titles and search descriptions

Give each page a title that makes sense in a search result. For example,
“Simulate condensational growth in Python” identifies a process and a task.
Follow with one or two sentences about what the reader can calculate, inspect,
or download. Put a Markdown article’s summary in its YAML `description`.
Edit topic explorer summaries in [the topic registry](../website/topics.json).

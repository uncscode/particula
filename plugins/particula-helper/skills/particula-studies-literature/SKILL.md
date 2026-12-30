---
name: particula-studies-literature
description: "Reproduce a published aerosol comparison and extend it with existing data and controlled Particula simulations. Use for process discovery, uncertainty analysis and finding-led literature reports."
---

# Analyze aerosol studies and write literature reports

For personal Compute results, use [particula-remote](../particula-remote/SKILL.md) to verify the attempt, retrieve approved files and check cleanup. Interpret only verified outputs and distinguish receipt checks from numerical evidence.

Use the [drafting and editing roles](../../references/drafting-and-editing.md)
when framing a study question or writing its report. An independently launched
literature analysis can originate the question. The study owner can select
it from the primary evidence and proceed without an intake interview.

For the methods section, use [saved citation reports](../../references/method-citations.md)
from the runs behind each result. Check each use against the original paper.
Keep unresolved sources visible and leave reference selection to the author.
A configuration preview alone cannot establish what contributed to a result.

## Choose a question whose answer changes the interpretation

Screen across publication years. Start from a phenomenon or disputed inference and read outward through original experiments, later measurements and analyses using different terminology. For scheduled discovery, roughly 12–20 distinct papers is a starting pool when useful leads are available. Widen it when the first results repeat the same question. The shortlist can be empty.

For each serious candidate, link four pieces of reasoning in ordinary scientific prose:

1. **What does the paper conclude?** Point to the measurement or comparison and the passage where the authors interpret it. Distinguish an assumption you infer from one the authors explicitly make.
2. **What would extend the paper’s interpretation?** Start with a quantity the authors measured or calculated. Their result may raise a question about another regime, a coupled process, a downstream observable or a possible explanation. Say what the authors already established and where the extension begins.
3. **What can the comparison tell us?** To distinguish causes, identify an observation with different expected responses and account for its uncertainty. To extend a finding, give a controlled calculation and an observable in physical units. For example, estimate how much an uncertain particle composition could change cloud-droplet number at a specified updraft. Report which inputs come from measurements and which describe a scenario.
4. **What else could we infer from the answer?** Say which part of the original conclusion would survive each outcome and what that would imply for a second observable, a model choice or another regime. Consider agreement, a reversal, and differences smaller than the uncertainty. Each can inform how another researcher uses the result. The direction and strength of the effect can remain open at selection.

For example, a difference in water uptake between two dry sizes could reflect composition, external mixing or non-ideal activity. Bulk chemistry and two growth-factor distributions leave those explanations entangled. If composition is measured for the relevant populations, test whether the residual from an additive water-uptake model persists across humidity. Its onset and magnitude could then identify where an activity correction matters. A sequence of familiar effects such as humidity, growth and extinction earns priority only when it exposes an unresolved inference.

For an older paper, follow forward citations and search independently for the mechanism, observable and experimental regime. Open the closest later primary studies. Cite what they tested, what they settled and the specific gap that survives. Drop a resolved question. If the search cannot establish whether it remains open, retain it as unverified. Record the search date and terms or citation trail so the novelty judgment can be revisited.

Rank by the interpretation a reader could gain, how well the published evidence anchors the comparison, and whether the calculation is feasible in Particula. Consider several directions from one baseline, such as stage-dependent chemistry, sensitivity to particle mixing state, transfer to a cloud parcel or an instrument response. Choose a primary question and follow connected directions when they clarify the result. A tie can reveal a prediction shared across plausible models or establish the precision a measurement would need. Keep teaching applications, technical checks and narrow instrument benchmarks identifiable for their own uses. An instrument question can rank highly when its answer changes a broader physical inference. Carry forward the researcher's judgments about each paper and comparison.

## Test the atmospheric consequence that motivated the paper

Read the introduction for the reason the authors studied this system. Compare that passage with the conditions and observables they actually tested. A chamber result can be convincing and still leave its atmospheric importance open. Ask what would have to remain true as the particles enter the setting the authors care about. Cite their motivation and identify the extension as our question.

Carry one measured quantity, or a range of model parameters consistent with it, into a comparison where the answer could change. Name the reference, the new process or environment, and a downstream observable with units. For example:

- **From a droplet to a cloud.** Two surfactant mixtures can take up similar amounts of water yet have different surface tensions. Does the mixture with lower measured tension still produce more activated droplets (cm⁻³) as rising air cools, the surfactant dilutes and growing droplets compete for vapor? Use matched seed spectra and updrafts. If time above the activation threshold matters, compare steady ascent with paired fluctuating updraft histories.
- **From a chamber to a moving air mass.** Given a chamber-constrained evaporation rate, does enough particle mass survive dilution during transport to reach a downwind site? Compare the same initial aerosol and travel time with and without repartitioning. Use excess particle mass per unit excess conserved tracer to distinguish evaporation from dilution, and bound the background vapor concentration that could change the answer.
- **From one plant precursor to mixed emissions.** Do single-precursor isoprene and α-pinene experiments predict the organic aerosol mass (µg m⁻³) when the two emissions mix before oxidation? Compare the prediction from separately oxidized precursors with co-oxidation at matched precursor consumption, seed loading and dilution. Account for partitioning to the combined organic mass before attributing a residual to cross-reactions. A mixture yield or product measurement can test that attribution.

Choose an extension when its answer would change the interpretation or use of the original result. Check whether later work already tested that particular transfer, which parts the current Particula checkout supports, and which would need a study-specific treatment. Record which inputs come from measurements and which describe a scenario. Carry the source uncertainty and the most consequential new assumption through the prediction. If plausible conditions give opposite outcomes, report where the conclusion changes and the observation that would decide it.

## From the paper to a new physical question

1. **Establish what the paper showed.** Choose a claim and its figure, table or equation. Identify what the authors measured, inferred, fitted and predicted. Record the data release and the conditions over which the claim was tested.
2. **Repeat the published comparison.** Start with the authors' inputs and observation conventions. Align time zero, size bins, units, sampling windows and detection limits. Where the paper supplies both observations and a model curve, show both alongside the Particula reference over their common coverage. Check a named feature numerically against the published value or extraction tolerance. Say whether you reran the authors' model, recovered its archived output, or digitized its curve. When only observations or theory are available, name the benchmark you could repeat and the part that remains unverified.
3. **Design an extension from the result.** Identify a gap the paper leaves open, even when its comparison reproduces well. Examples include an untested regime, a process the authors held fixed, two explanations consistent with the same observation, or a bias with a plausible correction. For competing explanations, state what each predicts and which existing observable could distinguish them. For an untested regime, specify the range to explore and the response that would mark a limit of the published result. Hold forcing, particle supply and instrument mapping common when isolating a growth law, for example. Follow the response across the available record and show where an apparent advantage weakens. Explain any restricted window or threshold.
4. **Test whether the evidence distinguishes the processes.** Compare the physical effect with data uncertainty, numerical refinement and plausible alternative assumptions. Where samples share a stage, event or run, preserve that dependence when estimating uncertainty. For a fitted mechanism, record what informed parameter or model selection, freeze the fit and score any reserved observations separately. An already inspected period can test transfer within a run. Predictive superiority across experiments needs comparable independent evidence. If mechanisms remain tied, give their common prediction and the condition where they disagree most.

When proposing a solution, define the problem and the success criterion before tuning. Compare the proposed change with the original treatment under matched conditions. Quantify what improves, what worsens, and where the gain survives uncertainty and refinement. State which outcomes observations support and which are predictions for an unobserved regime. A useful result can also explain why a proposed correction fails.

Let the question determine the simulation effort. Use paired runs for a single process change. When mechanisms interact, use [chamber analysis](../particula-chamber-analysis/SKILL.md) for bounded fits, ensembles or particle-resolved replay, and [reaction discovery](../particula-reaction-discovery/SKILL.md) for competing chemical pathways. A synthetic record with known mechanisms can test what a fit recovers. Evidence for a mechanism in the experiment comes from the observed record.

For these literature studies, follow up by reanalyzing an existing record, retrieving an accessible published dataset, or running a specified simulation. Give the data field or model change, observable and outcome that would change the interpretation. If an unmeasured quantity prevents attribution, state that limit. A simulation can bound its consequences.

For repeated fits, sensitivity runs or ensembles with an available CUDA GPU, use the [CPU/GPU timing guidance](../../references/cpu-gpu-timing.md) to choose a backend before scaling up. Preserve the physical meaning of each box when batching independent cases.

## Run a self-directed research loop

For a scheduled literature study, plan **three hours of active simulation and analysis** on the selected comparison. Start from the paper and the reproduced baseline. Set your own study goal in the packet. Name the physical question, observable, comparison and evidence that would support a conclusion, including an inconclusive one. For example, “Determine whether changing particle arrival times can account for the delayed count rise while preserving the measured spectrum.” Keep that goal visible as the individual tests change.

1. **Predict.** Use the last result to choose the uncertainty that matters most. Before the next run, record the hypothesis, its alternative and the result that would distinguish them. Pick the smallest informative simulation or analysis of existing data.
2. **Run and inspect.** Execute the comparison, link its inputs and saved output, and check the observable in physical units. Inspect where the change helped, had little effect or worsened agreement. Compare the difference with the relevant uncertainty.
3. **Choose the next test.** If the effect is clear, challenge it with refinement, a second diagnostic or another observed regime. If two explanations remain plausible, choose a condition where their predictions separate. If a hypothesis fails, retain the result and use it to narrow the next question. Keep reserved observations out of this adaptive search until the cases and settings are frozen.
4. **Checkpoint and repeat.** After each cycle, save a short entry with the prediction, completed comparison, quantitative result, interpretation, elapsed research time and next decision. Begin the next feasible test directly. On resumption, read the last entry and carry forward completed runs and time used.

Use the three hours while informative work remains. A first successful fit leaves room to challenge its explanation. If the goal has been answered and challenged, or no feasible extension of the baseline can add further interpretation, record the evidence for stopping early. At the time target, verify the strongest claim and queue the highest-value unfinished test under the study's outer limits. Summarize the decisions that changed the interpretation in the report.

## Analyze the results

Use Polars for study tables and NumPy arrays at simulation and plotting
boundaries. Use explicit join keys, units, time zones and sort order. Check
duplicate keys, missing values, interval endpoints and any interpolation
against the source data. Keep published scripts and downloads runnable with
`particula[data]` for tabular work. Avoid pandas imports and conversions.
List any additional scientific dependencies in the reproduction steps.

1. Read run metadata and numerical outputs before interpreting plots. Establish units, distribution representation, radius/diameter convention, species and process configuration.
2. Check NaN/Inf, negative concentrations/masses, number and mass trends, and the correct open/closed-system inventory. Condensation exchanges gas/particle mass; coagulation changes number while conserving mass in the ideal closed model. Boundary losses or sources require explicit budgets.
3. Distinguish per-bin counts, PDFs and dN/dlogD; integrate with appropriate widths and Jacobians. Never sum a continuous density as though it were per-bin counts.
4. Compare smaller time steps and finer resolution for numerical convergence. Report changes in physically relevant observables, not only plot appearance. For stochastic studies use independent seeds and uncertainty intervals when available.
5. Label axes and units; use logarithmic size axes where appropriate. Preserve numerical observations and export plots plus a short report of inputs, versions, checks and limitations. Reuse saved data for plotting-only changes; do not rerun physics or reconstruct values from images. Mark sampled observations explicitly rather than implying exact event times. Registered repository examples follow `../particula-docs/SKILL.md` for stable folders, bounded plot data and replot provenance.
6. For observations align units, sampling windows, instrument response and uncertainties; do not conflate calibration and independent validation. Separate numerical, parameter and structural uncertainty.
Deliver key findings, linked plots/data, quantitative check results and justified next steps. A successful bundled smoke test is not evidence that a model predicts a particular experiment.

## Build the publication draft from the research loop

Write the publication draft in the researcher's chosen manuscript or report. Use its existing filename, format and venue guidelines. When preparing a study for the Particula collection, write the manuscript in the study packet's `review.md`, or link from that file to the existing manuscript so there is one draft to revise.

### Make the main page stand on its own

Write for a researcher who opens only the main page and has never read the paper. Explain what motivated the authors, what they measured or modeled, and what their evidence established. Show which published comparison this study could reproduce and how well it held. Then identify the question it left open. Name what Particula carried forward from the paper, what we varied or held fixed, and what the new comparison lets the reader infer. Keep the principal result, its most consequential uncertainty and the next test together in the main narrative.

Read the main page as someone meeting both the paper and this study for the first time. Where the paper’s findings lead into our work, explain in plain language what we used Particula to do, why we chose that comparison, and how it produced the reported result. For example, a reader needs to know that we used Wagner’s freezing measurements to grow two simulated clouds and matched their ice mass before comparing how much light each transmitted.

Choose a plot or table that answers each core scientific section’s question before drafting it. Open with what the comparison showed and why it matters to the study question. Before the figure or table, tell the reader which cases to compare and what difference to look for. See the [worked section opening and figure guidance](../../references/drafting-and-editing.md#guide-the-reader-into-a-figure). Use a plot for a trend or crossover and a compact table for a few exact comparisons. Identify the observed and simulated cases, units and relevant uncertainty. Related comparisons can share labeled panels or rows.

Put exploratory perturbations, full sensitivity sweeps, refinement checks and replay instructions on linked supporting pages. Decide placement by asking whether removing a result would change the conclusion a reader takes away. If an alternative reverses the effect, makes it too small to measure, or changes the next test, keep that consequence and its decisive evidence on the main page. Link from that passage to the full comparison. For example, in the paired-cirrus study the overview needs the mass and light trajectories and the finding that allowing time-dependent freezing changes the size of the simulated optical reversal. The individual dry-air pulse shapes and integration time steps belong with the supporting calculations. Each supporting results page should give its question, evidence and interpretation, with a figure or table for the comparisons it covers.

Close with what another researcher could now infer or do, the conditions under which that inference holds, and one feasible next test. State what outcome of the test would change the interpretation. Link the original data, compact plot data and replay instructions from the relevant passage or study resources.

## Write a literature report

Give the drafter the selected question and the saved results. After the
editor checks the summary, conclusion and proposed future work using the
three reader questions in the drafting and editing roles, the study owner
applies any repairs and approves the copy against the paper and run evidence.

For the Particula collection, use the sequence below and choose headings that express the findings. For other venues, adapt the sequence, abstract length and figure placement to the submission format.

1. Pair the table-of-contents (TOC) figure with an unheaded 100–200 word opening directly below the title. Let the figure show the comparison and the prose explain the question, the reference study, the principal result and its implication. Include the decisive numbers and conditions. When a report has no TOC figure, the opening still stands on its own.
2. Head the background with the original paper’s relevant finding. In fewer than 300 words, explain what the authors measured or modeled and how their work motivates the comparison.
3. Present the repeated comparison before the Particula extension. Label measured series, the authors' model and each Particula case in figures and tables. Introduce follow-ups with the gap or discrepancy that motivated them. Use the [main-page guidance](#make-the-main-page-stand-on-its-own) to select the comparisons and place supporting work.
4. Close with the supported takeaway. For a proposed test, the heading can state what signal it could detect and under which conditions. Explain what the result lets the reader infer, where that inference is limited and what evidence could change it.
5. End with reproducibility information and study resources. Collect inputs, run conditions, versions, commands and saved outputs there. A **Study resources** section can serve this purpose on its own or follow **Reproducibility** with the site's generated links. Place footnote definitions at the end and keep reference markers beside the material they credit.

Let the reader see the contribution through a specific consequence, such as an assumption that reverses a prediction or an archived channel that distinguishes two explanations. Credit the original study and identify the model where needed for attribution.

Write the headline as the answer you would give a researcher. Lead with the comparison that has the clearest scientific consequence and name the observable, direction and decisive condition. A longer title earns its length when the added detail changes the interpretation. For example, “Particula predicts half the rise in ion concentration CLOUD measured from 7% to 70% humidity.” The counts establish a concentration discrepancy. Its cause could involve wall loss, production or sampling. When several explanations fit, the headline can say what the data constrain or which test would distinguish them.

When revisiting a report with several findings, ask which comparison would most change a reader’s interpretation or next experiment. A later test can earn the lead if its controls and uncertainty support that inference. State the observable, time, reference case and regime that give the effect its meaning. Check whether the ranking holds in another tested regime. A large percentage alone is a poor reason to promote a result.

### Write the finding into the heading

Draft the study title and each scientific section or subsection heading as the answer to the reader’s question. The paragraph below can then explain how the authors reached that answer. Keep the comparator, number, denominator or condition that changes its meaning. State what remains unresolved when the evidence gives only a bound or leaves competing explanations open. For example, these four headings answer the working questions from a paired-cloud study.

| Working question | Heading supported by the evidence |
| --- | --- |
| How long did the cloud with less ice block more light? | For five minutes, the freeze-dried cloud held less ice while blocking more light |
| How often did the optical order reverse? | With fixed freezing thresholds, the freeze-dried cloud transmitted more light in 59% of simulated pairs at 20 minutes |
| Did crystal area help explain the aircraft observations? | Crystal area improved extinction estimates on 13 of 15 flight dates |
| What would it take to distinguish the freezing models? | At 20 minutes, 48 pairs on a 707 m path gave about 90% simulated power to distinguish freezing models |

Read the title and headings alone, including those on supporting pages. Check each claim against its figure or table. Keep simulated frequencies, field observations and prospective detection power identifiable. A sampling time specifies when the observable was evaluated. A power estimate also depends on the effect, independent sample count and assumed errors. Give resource or replay sections short labels that help the reader find the data or perform the task.

For an approved runnable example in the Particula repository, use `../particula-examples/SKILL.md`.

After the narrative revision, read the final title, opening and conclusion beside the existing TOC figure. If the lead finding, comparator or interpretation changed, revise the figure and its alt text wherever the collection displays it. Keep artwork that still conveys the final comparison. For a new or revised graphical abstract, use `../particula-toc/SKILL.md` with the final title and comparison.

## Shared operating rules
Use the selected interpreter’s `python -m particula_docs --json` to locate and search version-matched installed docs before relying on the live site; see `../../references/sources.md` for commands and older-version fallback.
Read `../../references/compatibility.md` for tested versions and known numerical limitations.
Read `../../references/scientific-practice.md` before technical work and use `../../references/sources.md` to find authoritative documentation. Resolve these paths relative to this skill file, not the user's working directory.
Use the user's chosen local project and Python environment. Treat bundled files as read-only templates; write studies and results to the user's project. A host with local execution and file access is required to run on the user's computer. If unavailable, explain the limitation and provide runnable files; never describe proposed code as executed.
Check the installed version and actual signatures before using an API. Do not silently upgrade, replace a user's environment, or switch to the development branch to make an example work. Keep progress moving with reasonable, explicit scientific defaults for demonstrations; ask only for missing inputs that materially affect the requested study.

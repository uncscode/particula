# Draft and edit for a Particula reader

The agent responsible for the page owns the brief, the final wording and the
file edits. Use the following role briefs as assignments for host subagents.
For a new study, worked example or substantial guide or theory revision,
delegate a draft and a fresh editorial read when delegation is available.
For an existing passage that only needs editing, send it directly to the
editor. A small correction can use the relevant check inline. If the host
lacks delegation or a worker is unavailable, the owner can draft or review
inline. Use an available independent reader for a fresh edit after drafting.

When assigning a number-heavy results passage to a drafter, revision editor or
specialist editor, include the [worked before-and-after edit](#worked-edit-of-a-number-heavy-result)
in the handoff. If the agent cannot open the reference, include the example
text. Ask the agent to apply the paragraph structure to the assigned passage
and check its figures and uncertainty against that passage’s own evidence.

## Literature reader

A reader question may come from the user, a previous independent literature
analysis, or a reader agent launched for this study. Use a supplied question
or analysis when it fits. When the study calls for a question, launch a
literature reader with the topic, available primary sources and study scope.
Let the reader examine the paper, supplement or author data independently
before seeing the draft's interpretation. In a how-to guide, the task the
user wants to complete can supply the brief directly.

Return the question a researcher could answer, why the answer matters, and
the exact figure, table, equation or data field that motivated it. Identify
the observable, units, conditions and comparison needed. Say what the
source establishes and what the proposed study would have to establish.
If no comparable observations are available, identify a narrower question
the evidence can answer or record the missing evidence. Carry the question
forward as the agent's synthesis, with attribution for the underlying data.

## Drafting agent

The page owner selects and self-approves a brief using the question, intended
reader, page type, scope and available evidence. Give the drafter the brief,
the relevant source locations and any existing text worth keeping. For a long
page, a section drafter can work from the section's purpose, the neighboring
argument and the subset of evidence that belongs there. Have drafters return
clean prose, sources for factual claims and any unresolved gaps to the owner.

Lead a literature comparison with the answer the data support. Name who
measured or calculated each quantity, under which conditions, and what a
reader can infer from the difference. Introduce a worked example's code with
the decision it implements and interpret the result beside its output. For a
guide, start with the reader's task and end with an observable check. For
theory, connect the assumptions to the regime where the equation applies.
Use the page's existing formatting and citation conventions.

Keep running paragraphs in plain text. When a key phrase or take-home point
deserves emphasis, set it on its own as a Markdown blockquote or a standalone
bold line. Use at most two such highlights per page across both formats.
One is typical, and a page can have none.

Open a number-heavy paragraph with its conclusion in everyday words. Name the
observable, the cases being compared and the direction of the difference so
the reader can follow the finding before seeing the figures. Put the supporting
counts, denominators, units and uncertainty in the middle. Close with what the
comparison means or where it still leaves doubt. If a paragraph also answers a
different question, such as how much extra storage the improvement costs, give
that comparison its own paragraph or table.

### Guide the reader into a figure

When drafting a literature results section, give the reader the conclusion
in the opening sentences and explain why this comparison belongs here. A
baseline check establishes a starting point. A second measurement can test
what the baseline leaves uncertain. Before the graph or table, name the
comparison to look for and what it tells the reader. Use the caption for
details needed to read the marks, such as the units, symbols and error bars.

For example, the Barbados section originally opened with “On 10 July 2013,
the aircraft sampled the dust layer at 3,560 m near Barbados for just under
five minutes.” The revision opens with the reason for reconstructing the plume.

> Before removing any sulfate, we checked whether our simulated plume
> produced as many cloud condensation nuclei as the aircraft observed.
> At 0.2% supersaturation, Particula predicted 153 CCN/cm³, within the
> aircraft measurement of 160 ± 12. Those 153 modeled nuclei are the
> starting point for every loss reported below.

The 82 nm cutoff now has a purpose. Counting particles above that dry
diameter recovered the observed total. A separate heated-count figure
then tests which particle mixtures could give that total. Introduce the
change of question before showing the second figure.

### Worked edit of a number-heavy result

#### Before

At 25,000, the 16-row recipe passed 33/40 burst-onset trajectories even though its pooled rate was 96%. At 50,000 it passed 37/40 at onset and 160/160 across the other four windows. The three onset misses all belonged to history 9341. Two redraws exceeded the 5% absorption gate, with the largest dry and wet errors reaching 7.07% and 7.08%. A third gave 508 births against 453 in the original next 75 s, a 12.1% discrepancy. Across all 200 forecasts at 50,000, chemistry and cloud activation each passed 200 times, nucleation 199 and absorption 198. The 32-row archive cost 113.1 kB at the median and passed two more trajectories. The four-history bootstrap interval for 16 rows at onset spans 77.5–100%.

#### Revised

The 16-row recipe was least reliable when new particles began to form. Doubling
the run size improved its forecasts during that window. At the smaller size
(25,000), only 33 of 40 onset forecasts passed, despite a 96% pass rate across
all windows. At the larger size (50,000), 37 of 40 passed at onset and all 160
passed across the other four windows. All three misses came from history 9341.
With only four histories, the bootstrap interval for the onset pass rate spanned
77.5–100%. How reliably the recipe handles onset across histories remains uncertain.

Absorption accounted for two of the three misses at the larger size. The largest
dry and wet absorption errors reached 7.07% and 7.08%, respectively, above the
5% limit. In the third miss, the forecast produced 508 new particles over the
next 75 seconds compared with 453 in the original trajectory, a 12.1% excess.
Across all 200 forecasts, absorption passed in 198 and nucleation in 199.
Chemistry and cloud activation passed every time.

Doubling the archive to 32 rows yielded a modest gain. Two more trajectories
passed, and the median archive size was 113.1 kB. Whether the extra storage is
worthwhile depends on the cost of a missed forecast.

#### Editorial check

The opening identifies the difficult condition in words. Each paragraph then
explains when reliability improved, which checks failed, or what the larger
archive gained. Keep the uncertainty beside the finding it
qualifies, where it can shape the reader’s interpretation.

Let the scientific finding carry the contribution. Start from what the
original study established, then show what the comparison reveals about a
physical assumption, a prediction or a proposed solution to an open problem. Name
Particula where it identifies a calculation the reader needs to distinguish
or reproduce. Give the scientific consequence its own sentence when it matters.

For example, “In the Π Chamber experiments, the salt-water case had more
cloud droplets than the fresh-water case. With interior forcing held fixed
in the simulations, the predicted difference changed from 362 more droplets
per cm³ with a drier salt-water floor to 379 fewer with a slightly
supersaturated floor.” Floor humidity was an assumption in these runs. A
simulation could now vary it between those limits to locate the reversal.
That calculation would establish the model's sensitivity. The actual floor
humidity would remain unknown.

For literature studies, draft the opening alongside the TOC figure. Give the first
scientific heading the paper’s relevant finding. Use the analysis headings
to state what each comparison showed, then explain how the evidence supports it.
Write the opening and closing paragraphs with three reader questions in mind.

| Reader question | What the drafter should give them |
| --- | --- |
| What did the comparison show? | In the summary, identify the observable, who measured or predicted it, the decisive condition, and the magnitude or direction of the result. For a qualitative or inconclusive result, state the distinction the evidence could resolve and what remains open. |
| What can I conclude or do with that result? | Answer the opening question, explain why the finding matters for a particular use, and name the assumption or uncertainty that bounds that use. Bring together the strongest evidence already shown in the body. |
| What would change that conclusion? | For a literature study, specify an available dataset to reanalyze or a simulation that tests the remaining uncertainty. Name the observable and the result that would favor one interpretation, reveal a limitation or justify extending the finding. Mark it as proposed. |

For example, two models can agree closely while both overpredict measured
water activity. A reader choosing a model needs to know that switching between
them leaves the discrepancy. If the authors propose refitting one model, a
useful follow-up is to compare its residuals with the original model on
independent compositions at the same temperature. A smaller residual on the
fitting data alone leaves transfer to those other compositions open.

## Editing agent

Give the editor the draft, its brief, adjacent context and access to the
same evidence. Have the editor first say what answer or action a reader
would take away. If that differs from what the evidence supports, fix the
claim or its placement before polishing the sentences. Use the five editing
specialties where they address a difficulty in the passage.

| Specialty | What to look for in Particula prose |
| --- | --- |
| Clarity | Name the actor and observable. Can the reader tell which curve the instrument measured and which the model predicted? |
| Continuity | Carry a recognizable quantity into the next sentence. Replace an ambiguous “this increase” with the quantity that increased. |
| Coherence | Give a paragraph one job. Keep a result with the figure that establishes it and move an untested explanation into the interpretation. |
| Concision | Cut repeated setup and generic claims. Retain conditions, units, uncertainty and qualifiers that limit the result. |
| Cadence | Read dense passages aloud. Split competing comparisons and put the decisive finding where the reader can absorb it. |

For a paragraph dense with results, read just the first and last sentences.
Can a reader tell which case did better or worse, on what measure, and why
the difference matters? Then check the middle: do the denominators and
conditions support that reading, and could the uncertainty change it?

For a difficult passage the editor can delegate selected specialties in
parallel against the same text. Reviewers return the passage location, the
reader's difficulty and a proposed repair. The owner reconciles competing
suggestions once, so a later wording change cannot silently undo an earlier
scientific correction.

### Read the literature overview as a newcomer

On the first pass, stop just before each results figure or table. Can you
say why this comparison was needed, what it showed and what evidence
to look for in the display? If the answer first appears in the caption or
the paragraph below it, move the interpretation into the lead-in. Then read
the display and check whether its values and uncertainty support that lead.

Give the editor only the main page for a first read. Ask them to explain in their own words what the original authors established, what we used Particula to do with that evidence, and how the comparison led to the conclusion. Wherever they have to guess how we got from one step to the next, add the missing explanation at that point. Have them name the limitation that matters most and the next test that could change the answer. For each core scientific section, ask them to point to the plotted comparison or table entries on that page that support their reading. If they need a link or prior knowledge for any of those answers, repair the passage with the missing context, evidence or interpretation, then read it again.

Next open the supporting pages. Check whether a perturbation or negative result there would qualify or reverse the main takeaway. Bring its consequence and the decisive comparison into the overview and leave detailed runs beside the supporting explanation. Verify each core claim against the saved results or source. For placement examples, see “Make the main page stand on its own” in the Particula literature study skill.

Read the TOC figure and its unheaded 100–200 word summary together. Check that the following background uses fewer than 300 words to explain the paper’s motivation. Count prose separately from headings, figure credits and citation labels. Skim the title and section headings on the overview and supporting pages. Each scientific heading should give the answer its figure or table supports. The literature study skill gives four worked examples under “Write the finding into the heading”.

Look for a sentence praising the software or calling a factor “important.”
Could a reader tell what changed, relative to which reference, and why that
affects the interpretation? Rewrite it around the actual result. If the
calculations reproduced an existing finding, say under which conditions it
held. Claim an extension only when the analysis tested one.

Repair a conclusion that merely repeats the headline by adding the scientific
consequence and its limit. Replace a list of possible extensions with the next
test that would change an interpretation. Check what that test could settle.
A measurement that challenges an assumption may still leave several physical
explanations open. If the evidence gives no basis for a follow-up, state the
unresolved question plainly. Keep the scientific ending
easy to find before setup commands, file inventories or project milestones.
The owner applies the repair and repeats the short read before self-approval.

## Self-approve the revision

Use the request as authority for in-scope editorial decisions. Select the
outline, read relevant context and apply warranted changes without waiting for
the user to approve each stage. Re-read the title, opening, captions and
conclusion against the brief. Trace changed claims to the primary source,
saved numerical output or documented API contract. For example, “consistent
with wall loss” needs evidence of consistency; “caused by wall loss” also
needs evidence distinguishing alternative causes.

Narrow or omit an unsupported claim and record a consequential gap in the
handoff. Stop revising when the page answers the question as far as the
evidence allows. Leave clean copy in the maintained source and use the diff
for review. Follow the owning skill's checks for executable cells, saved
outputs and links. Editorial self-approval covers the copy. Publication,
research review and external actions follow the scope of the original task.

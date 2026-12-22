# Add Theory

Help a reader decide when a model applies and predict a result before
running the code. Extend the relevant [Theory](../../../theory/index.md)
page when it answers the same question. Keep software design in
[Code Concepts](../../architecture/index.md) and numerical evidence with
the [study](../../../studies/index.md) that produced it.

## Start a numbered section

Use the [scientific style guide and notation registry](../../theory-style.md)
to set the learning objectives, symbols and checks for your example.
Open the [Theory section showcase](../../templates/theory-section.md).
Try the link into the closed derivation. Focus the numbered citation with
Tab, dismiss its note with Escape and press Enter to follow the source.
Download the Markdown from the showcase or copy the same file in a checkout.
From the repository root, substitute your own topic folder and filename.

```sh
cp docs/contribute/templates/theory-section.md docs/theory/properties/my-section.md
```

1. Keep `theorySection: true` in the frontmatter. Replace the description,
   title and every `0.0` in headings, IDs, equation labels and links with
   the section number. Replace the example, source notes and images. Check
   the relative paths if you use a different folder depth.
2. Open with a question, the result and its conditions. Put the graphical
   abstract in its own paragraph immediately before the text. Name the image
   `toc.svg`, `toc.png` or `toc.webp` in the section’s own image folder.
   Under **Knowledge graph**, show how the ideas relate with a pictorial
   GRINDE map. Describe one connection and lead into the first calculation.
3. Carry one example across the numbered subsections. Keep the governing
   result, assumptions and units visible. Put intermediate steps inside
   `<details class="theory-proof">` with a descriptive summary. Keep blank
   lines around Markdown within the disclosure. Use a unique anchor such as
   `theory-0.0.1-eq2` for each equation and keep existing addresses stable.
4. Attach a numbered link to the claim it supports. In
   `[[1]](#source-id "Author (year) · page · supported step")`, the title
   supplies the hover and focus note. Match the ID in **Sources**, give the
   full reference and link back to each use. Verify the source and any
   Particula citation records against the calculation in both directions.
5. Explain a quantitative plot, check a Particula result independently and
   change one assumption to show where the result fails. Answer the opening
   question and connect it to the next one. Link only to pages that exist.

Compare the finished page with [§3.1](../../../theory/properties/size-distributions.md).
Check the graphical abstract beside the text on wide screens and above it on
phones. Figures should dim to 80% opacity in dark mode while captions stay
bright. Check that narrow plots, maps and tables are centered. Keep
equation numbers flush right, beside the formula when space permits and
just below it otherwise. Check the shared equals column in multiline
derivations and follow a direct link to a closed proof. Inspect light mode
and print at full brightness. Print should reveal all derivations and
restore their prior state afterwards.

## What to include

State the physical question, assumptions and governing equation. Define
each symbol and its units beside the equation. Cite the primary source
for the model and identify any assumptions you added.

For example, how much of a tracer remains after one chamber volume of
clean air has passed through? Assume a perfectly mixed chamber of fixed
volume $V$ (m³), constant equal inlet and outlet flows $Q$ (m³/s), no
incoming tracer and no other sources or losses. The outlet carries the
current chamber concentration $c$ (kg/m³). Conservation of tracer mass gives

$$
V \frac{dc}{dt} = -Q c, \qquad
c(t) = c(0) \exp(-Qt/V).
$$

Here $t$ is elapsed time in seconds. The exponent is dimensionless.
Zero flow leaves the concentration unchanged. With positive flow, one
residence time $V/Q$ leaves $1/e$ of the initial concentration, about
36.8%. Mixing lets some of the incoming clean air leave while some of
the original tracer is still present.

Link this prediction to the [chamber calculation](../../../guide/processes/dilution.md#convert-a-chamber-flow-reading-to-a-dilution-coefficient)
and link back from the worked result to the equation. A reader can then
compare the [coefficient](Add_Function.md) and the simulated decay separately.

## Steps

1. For a distinct explanation, choose a descriptive lowercase filename
   under the owning topic in `docs/theory/`. Link it from the folder's
   `index.md` for offline readers.
2. For a new page, add a sidebar entry to `website/navigation.json` and
   classify the source in `website/topics.json`. For an existing page,
   check its current topic links.
3. Run `python scripts/docs_topics.py` from the checkout root, then
   [build and check the site](../../documentation.md#check-the-change).
   Inspect the rendered equation, units and links in both directions.

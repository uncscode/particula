# Add Theory

Help a reader decide when a model applies and predict a result before
running the code. Extend the relevant [Theory](../../../theory/index.md)
page when it answers the same question. Keep software design in
[Code Concepts](../../architecture/index.md) and numerical evidence with
the [study](../../../studies/index.md) that produced it.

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

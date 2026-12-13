# Experimental design and process discrimination

Start with a process swap and follow its predicted change from the simulated
aerosol to the instrument. Each example varies a measurement or calibration,
then checks how often fresh simulated campaigns distinguish the competing
processes. The [experimental design guide](../../../guide/experimental-design.md) shows how
to start from your own aerosol state. The two-size collision example provides
an analytical starting point. The [theory guide](../../../theory/methods/experimental-design.md)
explains the probabilities and how to transfer the decision rule to observations.

## Choose a comparison by the measurement you can change

| Experimental choice | What to compare in the worked study |
| --- | --- |
| Prepare more chambers or recalibrate the size channels? | In the [collision experiment](coagulation.py), compare paired tracer losses across runs that share one calibration. Common dilution cancels between sizes, while relative channel drift persists across preparations. |
| Count more particles at each supersaturation or tighten its calibration? | In the [activation scan](activation.py), compare the displacement of activation curves across dry sizes after refitting the activity law and calibration. |
| Add a vapor trap to a diameter measurement? | In the [evaporation experiment](evaporation.py), compare two trap detection limits. A reading below threshold can distinguish models if they predict different amounts of vapor above that limit. |
| Measure a product fragment during a purge? | In the [chemistry experiment](chemistry.py), follow the gas and particle signals through the purge and test what the product-sensitive channel adds to the bulk measurements. |

<!-- STUDY_LIST_START -->
- [Which particle losses distinguish two collision kernels?](coagulation.py)
- [Can a DMA–CCN scan resolve organic co-condensation?](activation.py)
- [Can vapor measurements separate slow diffusion from low volatility?](evaporation.py)
- [Which particle products return to the gas after a purge?](chemistry.py)
<!-- STUDY_LIST_END -->

## What does a positive result tell you?

In the [collision experiment](coagulation.py), the eight-run design with tighter
calibration detects attraction in 9,815 of 10,000 simulated campaigns generated
with attraction. The same rule also signals attraction in 561 of 10,000
hard-sphere campaigns. The first fraction measures power. To ask how often
a positive result points to the correct mechanism, you also need to know how
often each mechanism occurs among the campaigns you test.

Suppose, for illustration, that one campaign in ten has attraction and the
rest follow the hard-sphere model. Applying the saved rates to 100,000
campaigns gives 9,815 expected true detections and 5,049 false detections.
About 66% of the positive results would then come from the attraction model,
even with 98.15% power. The example assigns the one-in-ten frequency for
illustration. The equal-sized simulation groups estimate the two detection
rates and supply no estimate of that frequency in nature.

## How long does the chemistry fit take?

The RTX 5060 completed each of these small fits faster than Warp CPU.
Times are the fastest of three warmed runs in seconds. The two-experiment
fit shares the reaction rate and fits a separate gain in each experiment.

| Training experiments | Starting points | Warp CPU (s) | RTX 5060 (s) |
| --- | --- | --- | --- |
| 1 | 1 | 1.238 | 0.322 |
| 1 | 2 | 1.705 | 0.636 |
| 2 | 2 | 7.859 | 1.266 |

For two experiments and two starts, the fitting loop uploaded 96 bytes
and downloaded 80 bytes of explicit array data in total. Binding the
observations and network beforehand uploaded 2,604 bytes per experiment.

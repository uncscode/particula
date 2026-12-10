# Condensation and chemistry

<a id="condensation"></a>

Compare vapor transfer, particle growth and chemical reaction rates with independent reference calculations.

## Diagnose a disagreement in particle growth

Suppose two calculations conserve total material but predict different particle sizes at the end of an interval. Conservation checks the combined particle and vapor inventory. To check how quickly material moved between them, compare the same particle radius or vapor concentration at matching physical times.

| Question | Comparison to run |
| --- | --- |
| Does the direct GPU step implement its specified update? | Start with the [independent four-substep calculation](direct-kernel/gpu_condensation_parity_walkthrough.py). Use the same initial inventories and step duration, then inspect the particle and gas changes together. |
| Does a fixed step resolve the growth or evaporation? | Use the [condensation timestep study](stiffness.md). Hold the initial state and physical duration fixed and compare the endpoint at smaller steps. Two implementations can agree while sharing the same timestep error. |
| Can the interval between coupled process updates explain the difference? | Follow the [split-step refinement procedure](../../../guide/processes/numerical-integration.md#check-the-split-interval-against-the-accuracy-you-need). Reduce the outer interval with fixed component tolerances, then check the component tolerances separately. |

<!-- STUDY_LIST_START -->
- [Adaptive integration and splitting assessment](adaptive/index.md)
- [Check CUDA condensation against independent equations](direct-kernel/gpu_condensation_parity_walkthrough.py)
- [Condensation error across a measured timestep grid](stiffness.md)
- [Native gas chemistry qualification](gas-chemistry.md)
- [Recovering initial size after closed-box condensation](initial-size/index.md)
- [Resolved chemistry qualification](resolved-chemistry.md)
- [When sparse AIOMFAC activity tables pay off](aiomfac-sparse/index.md)
<!-- STUDY_LIST_END -->

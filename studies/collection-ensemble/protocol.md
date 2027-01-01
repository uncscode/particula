# Prospective test for #2854

Use 16 drops of radius 10 µm and eight of four times that volume in a
closed parcel. Set the constant rate per unordered pair to 0.08/s and
match that rate for the initial unlike pair under geometric differential
settling with speed proportional to radius squared. Compare 2,048 resolved
continuous-time histories with 256 independent histories per setting.
Observe at 0.5 and 1 s. Use 2+4, 4+8 and 16+8 records with 2, 8 and 32
equal steps per second. Separately use statistical full pairs with caps
8, 4, 2 and 1 and two half-second calls. Seed each arm from disjoint
integer ranges starting at 28540000 with stride 10000, reference first,
then increasing records and steps, then descending caps, constant first.

At 1 s require mean number within 1 drop, each mean spectral count
(1, 2–3, 4–7, ≥8 initial small-drop volumes) within 0.75 drop, mean
fraction of total mass at ≥8 within 0.08 and number variance within
2 drops squared. Require the probability of first observing a drop at
≥8 by each observation within 0.12. Use pointwise approximate 95%
normal intervals on independent differences (variance via fourth moment).
Pass only if every interval lies within its margin. Fail if any interval
lies wholly outside. Otherwise leave unresolved. These exploratory margins
target about one member, four small-drop masses and one onset in eight.
They do not guarantee familywise coverage. Reject nonphysical output or
relative inventory error above 1e-10. Record time and work without a speed gate.

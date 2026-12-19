# Prescribed cloud circulations

Choose the example by what moves through the cloud. The two KiD-A examples
prescribe a wind field. The ICON example starts with the path of one
air parcel from a weather simulation.

| What do you want to follow? | Where to look |
| --- | --- |
| [Lift at a fixed location](kid_cloud_sections.py) | Find the strongest upward mass flux in three east–height sections of the Hawaiian shower. The time series compares wind speeds in two other clouds. |
| [Particles moving through a storm](kid_squall_line.py) | Follow three releases relative to the storm. Compare their paths with the air velocity, then check how much material stays aloft, deposits or leaves. |
| [Air rising through a front](frontal_trajectory.py) | Read altitude, pressure, temperature and vapor against hours from the onset of ascent. Negative times show the inflow. |

All three run on a CPU. Install `particula[gpu,plot]` for the full set.
The squall line and frontal replay use Warp on the CPU. For the frontal
replay, download the ZIP so the script can read the archived track.

<!-- STUDY_LIST_START -->
- [How does a parcel ascend through a warm conveyor belt?](frontal_trajectory.py)
- [Where do particles go in a storm-relative squall line?](kid_squall_line.py)
- [Where does the Hawaiian shower lift air as it intensifies?](kid_cloud_sections.py)
<!-- STUDY_LIST_END -->

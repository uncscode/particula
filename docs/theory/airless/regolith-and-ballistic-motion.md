---
theorySection: true
theorySymbols:
  t: local-time-since-free-flight-start@theory-24.1.2-p1
  x: local-horizontal-distance@theory-24.1.2-p2
  z: local-height-relative-to-free-flight-start@theory-24.1.2-p2
  v: local-speed-at-free-flight-start@theory-24.1.2-p2
  θ: local-angle-at-free-flight-start@theory-24.1.2-p2
  g: local-lunar-gravity@theory-24.1.2-p2
  T: local-flight-time@theory-24.1.2-p3
  H: local-peak-height@theory-24.1.2-p3
  X: local-landing-distance@theory-24.1.2-p3
  Δz: local-signed-landing-height-change@theory-24.1.2-p36
  w: local-upward-velocity-at-free-flight-start@theory-24.1.2-p36
  R: local-moon-radius@theory-24.1.2-p22
  v_esc: local-surface-escape-speed@theory-24.1.2-p23
  r: local-distance-from-center@theory-24.1.2-p25
  s: local-distance-from-center-during-climb@theory-24.1.2-p25
  r_0: local-distance-from-center-at-free-flight-start@theory-24.1.2-p26
  E: local-energy-per-mass@theory-24.1.2-p26
  L: local-angular-momentum-per-mass@theory-24.1.2-p26
  f: local-radial-motion-function@theory-24.1.2-p28
  b: local-turning-distance-from-center@theory-24.1.2-p39
description: Tell apart two lunar grains that land in the same place, recover how each one left the ground, and see why the flight cannot say what launched it.
---

# 24.1 Regolith, adhesion and ballistic motion

<a id="theory-24.1"></a>
<a id="theory-24.1-fig1"></a>
![Two grains leave one point on cratered lunar ground at 10 m/s and reach the same spot 53.5 m away. The high path takes 10.7 s and the low one 6.2 s. Dots mark each second.](../../images/lunar-regolith/toc.svg)

<a id="theory-24.1-p1"></a>
Two grains break free of the Moon’s loose surface layer, called *regolith*. Let the push end as each one leaves level ground at 10 m/s. Each is then in *free flight*. Its path is *ballistic*, which means that gravity is the only force that matters. One grain rises at 30° above the horizontal, the other at 60°. Both land **53.5 m** away on level ground. How could you tell which was which? Time them. The low flight lasts **6.2 s** and the high one **10.7 s**. Even if the speed is unknown, the distance and time of a level hop give both speed and angle. The direction from launch to landing gives the bearing. Speed, angle and bearing make up the launch *velocity*. A boot, a meteoroid impact or rocket exhaust could give a grain that velocity. To tell those causes apart, we need evidence from before free flight began.

## Knowledge graph

<a id="theory-24.1-fig2"></a>
<img src="../../images/lunar-regolith/map.svg" width="400" alt="A map of an impact launch, set across the lunar surface. At the top, in free flight, paths of 10.7 s at 60° and 6.2 s at 30° share both ends. The label reads gravity only, level ends, one plane. Two arrows lead down from the paths to the velocity. The arrow from distance alone, 53.5 m, is crossed out. Even at a known 10 m/s it cannot tell 60° from 30°. The arrow from distance and time, 53.5 m in 10.7 s after the push, gives both 60° and 10 m/s. Large words across the surface say that velocity carries over and the grip does not. Below, an impact pushes a grain and adds speed until the grain clears the bed. A box named grip lists attraction, locking and friction, which can resist the push. Gravity is separate. It bends the path in flight and pulls down on the pushed grain." />

<a id="theory-24.1-p2"></a>
Start with the two arcs at the top. They have level ends, and each stays in one upright plane from launch to landing. Follow the crossed arrow down. Even if we know that the speed was 10 m/s, 53.5 m alone fits two angles. If the speed is unknown too, many launches fit. Now follow the arrow beside it. For the same level hop, 53.5 m in 10.7 s gives both 60° and 10 m/s. Both arrows lead to the velocity the grain had when its push ended.

<a id="theory-24.1-p3"></a>
How did the grain get that velocity? Look below the surface. An impact pushes the grain while its neighbors hold it by attraction, friction and interlocking, which together make up the grip. Gravity pulls it down as well, but gravity is not part of the grip. In this picture the push ends as the grain clears the disturbed bed and loses its last contact. The grip ends there too, and gravity goes on to bend the path. Rocket exhaust can keep pushing after the grain has left the ground. Free flight then starts later, possibly above the landing point, and the difference in height has to be measured too. Now imagine a grain held more tightly. It may take more work to free it. If it begins free flight with the same velocity from the same point, however, it follows the same path. What evidence could tell us how strongly the bed held it?

<a id="theory-24.1.1"></a>
## 24.1.1 Regolith and cohesion

### What holds a grain down?

<a id="theory-24.1.1-p1"></a>
Regolith is a layer of loose rock fragments and dust. On the Moon it is made mainly by meteoroid impacts, which break rock, melt some of it into glass that binds grains together, and turn the soil over [[1]](#guide "Abel et al. (2023) · Appendix A.2 and A.2.1, p. 39 · Regolith as loosely consolidated fragments, formed mainly by impacts that break, melt and overturn it."). There is no rain or wind to do this work.

<a id="theory-24.1.1-p2"></a>
Four words are easy to mix up. *Adhesion* is attraction between two surfaces in contact, whether grain and glove or grain and grain. *Cohesion* is the strength a bed of soil keeps when nothing presses its grains together. Adhesion between grains can supply it, and so can interlocking. *Friction* resists sliding while surfaces are pressed together. *Trapping* holds a grain by shape, as when it lodges in a weave or stops against a rock. Interlocking in the bed is the same kind of hold. A trapped grain can come free without any attraction having to be broken. An adhering grain needs a pull even from a smooth plate. Compare [adhesion on a dusty floor](../dynamics/surface-reservoirs.md#theory-5.4.4-p1). The contact matters in both places, but on the Moon we cannot count on a wind to pull the grain away.

<a id="theory-24.1.1-p3"></a>
Lunar soil does cohere a little. At the Apollo 11 site it formed clods and stood in vertical faces a few inches high, and the holes left by core tubes stayed open [[2]](#apollo "NASA SP-214 (1969) · p. 106 · Clods, vertical slopes and intact core holes as signs of small, finite cohesion. No force or deformation instrument was used."). No instrument measured the force. These are signs that a grip exists, not a value for it.

### What the landing showed

<a id="theory-24.1.1-p4"></a>
How hard must something push to move this soil? The Apollo 11 descent offers a clue, with rocket exhaust as the push. Aldrin first saw disturbed soil from about 73 m up, and Armstrong noticed substantial haze at about 30 m [[2]](#apollo "NASA SP-214 (1969) · p. 94 · Aldrin’s first evidence of disturbed material at about 240 ft and Armstrong’s substantial haziness at about 100 ft."). The first is a sign of motion and the second a thick haze, so the two heights do not conflict. By touchdown about three quarters of the visibility was gone [[2]](#apollo "NASA SP-214 (1969) · p. 35 · Streaming dust thickening to about 75 percent loss of visibility at touchdown."). A sheet of fine dust spread outward close to the ground, and larger rocks deflected it [[2]](#apollo "NASA SP-214 (1969) · p. 49 · Fine dust moving radially from the plume, close to the surface and deflected by larger rocks.").

<a id="theory-24.1.1-p5"></a>
Can the height of that first sighting tell us how strong the grip was? Compare 73 m with two calculations. A soil model had predicted noticeable erosion only below about 7.6 m. For soil with no cohesion, the report estimated that motion would begin at about 300 m [[2]](#apollo "NASA SP-214 (1969) · p. 96 · Observed onset above the predicted 25 ft, the surface-layer and crater explanations, and the 1000 ft estimate for cohesionless soil."). To explain the high sighting, its authors suggested a top layer less cohesive than the soil below, or an effect of a crater on the flight path. They added that the crew might not have noticed motion from 300 m. The height at which someone first sees dust also depends on the light and on where they look. It does not convert into a force.

### Stuck or trapped?

<a id="theory-24.1.1-p6"></a>
The astronauts’ gear shows grains being held. Fine soil collected on boots, suits and cables. Most of it fell off the suits when the astronauts kicked the lander’s strut, but the fabric stayed discolored, so some grains remained [[2]](#apollo "NASA SP-214 (1969) · p. 105 · Fine soil on boots, suits and cables. Most fell off when the strut was kicked, and discoloration showed that some stayed."). Was the rest stuck or trapped? The Apollo 14 crew reported that dust clung to soft, porous materials and came easily off metals [[3]](#gaier "Gaier (2005) · p. 34, reprinting the Apollo 14 Mission Report, p. 9-11 · Dust clings to soft, porous materials and is easily removed from metals."). That fits trapping in the weave. It would also fit a stronger attraction to fabric, because the two surfaces differed in both texture and material. **What stays behind shows that grains were held. It does not show how.**

<a id="theory-24.1.1-p7"></a>
A test could press the same grains against smooth and woven pieces of one material, in vacuum, and measure the pull needed to free them. A larger pull from the weave would show that texture matters. It would not yet show trapping, because a weave also changes the area that touches and so the adhesion. To see trapping, film the grains during the pull and look for ones caught behind a fiber.

<a id="theory-24.1.1-p8"></a>
The studies cited here give no such force measurement for individual grains of returned lunar dust. A different experiment used a crumbly rock returned by Apollo 11. When researchers brought two fresh fracture faces back together in ultrahigh vacuum, they measured about 8 mN of adhesion. Within about 15 minutes the force fell below their detection limit. After two later breaks there was no measurable force [[4]](#grossman "Grossman et al. (1970) · p. 2173 · About 800 dyn after one fracture of sample 10065-33, below measurement in about 15 min, and no adhesion after two further fractures. P. 2171 gives the method and an accuracy of about 100 dyn, p. 2172 the sample."). The 8 mN is the total across the whole fracture. We cannot turn it into a force per grain, because the number and area of the contacts are unknown.

<a id="theory-24.1.1-p9"></a>
So the ground leaves us with an unknown grip and several possible pushes. The flight is simpler. What can it tell us?

<a id="theory-24.1.2"></a>
## 24.1.2 Impact ejecta, charge and ballistic return

### Start the clock when the push ends

<a id="theory-24.1.2-p1"></a>
In the [bright ring around a young star](../disks/what-disk-images-constrain.md#theory-23.4.2-p35), [drag changes the motion of a pebble relative to the gas](../disks/coupling-to-orbiting-gas.md#theory-23.1.1-p3). Here we ask how much of the launch a grain’s path preserves without that drag. Start the clock when gravity becomes the only significant force. Let $t$ measure time from that instant, and measure distance from where the grain is then. Losing contact with the ground is not always enough. Suppose exhaust lifts a grain at one moment and stops pushing it half a second later, 2 m up. The clock starts at the later moment, and the 2 m must enter the calculation. First take the simplest case, a hop that starts free flight at ground level. We follow an uncharged grain until it first touches level ground again.

<a id="theory-24.1.2-p2"></a>
At $t=0$ the grain has speed $v$ at an angle $\theta$ above the horizontal. Let $x$ be the horizontal distance along its direction of travel. Let $z$ be its height relative to the starting point, positive upward, so that $z=0$ where free flight begins. Lunar gravity is $g=1.62$ m/s² downward [[5]](#moon "NASA NSSDCA Moon Fact Sheet · Bulk parameters · Surface gravity 1.62 m/s²."), and over a short hop we take it as constant. Nothing acts sideways, so $x$ grows steadily while $z$ rises and falls.

<a id="theory-24.1.2-eq1"></a>
[Equation 24.1.2.1](#theory-24.1.2-eq1) · Position during free flight

$$
\begin{aligned}
x&=v\cos\theta\;t,\\
z&=v\sin\theta\;t-\tfrac12 g t^2 .
\end{aligned}
$$

<a id="theory-24.1.2-p3"></a>
The grain’s mass and size do not appear. Gravity gives every grain the same acceleration, and here no other force acts. On level ground the grain lands where $z=0$ again, which gives the flight time $T$. The climb stops halfway, at $T/2$, which gives the peak height $H$. Putting $T$ into $x$ gives the landing distance $X$.

<a id="theory-24.1.2-eq2"></a>
[Equation 24.1.2.2](#theory-24.1.2-eq2) · Time, peak and distance of a level hop

$$
\begin{aligned}
T&=\frac{2v\sin\theta}{g},\\
H&=\frac{v^2\sin^2\theta}{2g},\\
X&=\frac{v^2\sin2\theta}{g}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · One landing for two angles (Equation 24.1.2.3)</summary>

<a id="theory-24.1.2-p4"></a>
Set $z=0$ in [Equation 24.1.2.1](#theory-24.1.2-eq1). One solution is the launch, $t=0$. The other is $T$. The vertical speed $v\sin\theta-gt$ reaches zero halfway, at $T/2$, and putting that time into $z$ gives $H$. Put $T$ into $x$ to get the distance.

<a id="theory-24.1.2-eq3" tabindex="-1"></a>
[Equation 24.1.2.3](#theory-24.1.2-eq3) · Landing distance and its partner angle

$$
\begin{aligned}
X&=v\cos\theta\;\frac{2v\sin\theta}{g}\\
&=\frac{v^2\sin2\theta}{g},\\
\sin2(90^\circ-\theta)&=\sin(180^\circ-2\theta)\\
&=\sin2\theta .
\end{aligned}
$$

<a id="theory-24.1.2-p5"></a>
At equal speed, launches at $\theta$ and $90^\circ-\theta$ therefore travel the same horizontal distance. The sine is largest when $2\theta=90^\circ$. So 45° has no partner, and it gives the longest distance, $v^2/g$.

</details>

<a id="theory-24.1.2-p6"></a>
Try it by hand. At 30° and 60°, the doubled angle $2\theta$ is 60° and 120°, and the two sines are equal. In one step, 10² × sin 60° / 1.62 is 53.46 m, or 53.5 m once rounded. The 60° grain spends less of its speed going sideways, and it stays up longer by just enough to make up for it. Any two angles that add to 90° pair up in this way. At 45° the doubled angle is 90°, where the sine is largest, so for a given speed **45° reaches farthest on level ground**. This block repeats the calculation and adds a slower grain.

```python
import numpy as np

gravitational_acceleration = 1.62  # m/s^2, constant and downward
launch_speed = np.array([10.0, 10.0, 5.0])  # m/s
launch_angle = np.array([30.0, 60.0, 30.0])  # degrees above horizontal

horizontal_speed = launch_speed * np.cos(np.radians(launch_angle))  # m/s
vertical_speed = launch_speed * np.sin(np.radians(launch_angle))  # m/s

# Launch and landing are at the same height. Gravity is the only force.
flight_time = 2 * vertical_speed / gravitational_acceleration  # s
peak_height = vertical_speed**2 / (2 * gravitational_acceleration)  # m
horizontal_range = horizontal_speed * flight_time  # m

print("speed (m/s)  angle (deg)  time (s)  peak (m)  range (m)")
for row in zip(
    launch_speed, launch_angle, flight_time, peak_height, horizontal_range,
    strict=True,
):
    print("{:11.0f}  {:11.0f}  {:8.2f}  {:8.2f}  {:9.2f}".format(*row))
```

```text
speed (m/s)  angle (deg)  time (s)  peak (m)  range (m)
         10           30      6.17      7.72      53.46
         10           60     10.69     23.15      53.46
          5           30      3.09      1.93      13.36
```

<a id="theory-24.1.2-p7"></a>
Halve the speed at 30° and the time halves, while the peak and the distance fall to a quarter. Compare the peak heights of the two 10 m/s grains in [Figure 24.1.2.1](#theory-24.1.2-fig1).

<a id="theory-24.1.2-fig1"></a>
<img src="../../images/lunar-regolith/hops.svg" width="375" alt="Height against horizontal distance in meters for two arcs that share a launch point and a landing point 53.5 m apart. A dashed 60° arc peaks near 23 m and is labeled 10.7 s. A solid 30° arc peaks near 8 m and is labeled 6.2 s." />

**Figure 24.1.2.1.** At 10 m/s the dashed 60° path peaks at 23.1 m and the solid 30° path at 7.7 m. Both reach 53.5 m on level ground under gravity alone. Horizontal and vertical distances share one scale.

### What if the ends are not level?

<a id="theory-24.1.2-p8"></a>
How level must the ground be? A level hop lands with the vertical speed it started with, now directed downward. The low grain therefore arrives moving 8.66 m/s across and 5 m/s down. If the landing spot is 1 cm higher, the grain meets it early and falls short by about 0.01 × 8.66/5 = 0.017 m, or 17 mm. For the 60° grain the two speeds trade places, and the loss is only 6 mm.

<a id="theory-24.1.2-p36"></a>
For a larger change, find the new flight time. Let $\Delta z$ be the landing height minus the height where free flight starts, so it is negative for a drop. Let $w=v\sin\theta$ be the upward part of the starting velocity, negative if the grain starts out moving down. Set $z=\Delta z$ in [Equation 24.1.2.1](#theory-24.1.2-eq1). When there are two crossings, the later one is on the way down. If they coincide, the grain just touches that height at the peak.

<a id="theory-24.1.2-eq9"></a>
[Equation 24.1.2.9](#theory-24.1.2-eq9) · Landing time with a height change

$$
\begin{aligned}
T&=\frac{w+\sqrt{w^2-2g\,\Delta z}}{g},\\
T&>0 .
\end{aligned}
$$

<a id="theory-24.1.2-p45"></a>
Accept only a real, positive time, and check that nothing blocks the path. A negative number under the root means the grain never gets that high. An upward start can reach any height up to its peak. A start that is level or already heading down can reach only a lower one. Let exhaust release a grain at 10 m/s, aimed 10° *below* the horizontal, so $w$ is −1.74 m/s. For a ledge 0.5 m higher the formula returns −0.34 s, a crossing before the clock started. Reject it. For ground 2 m lower the grain lands after 0.83 s.

<a id="theory-24.1.2-p37"></a>
Now release a grain 2 m up at 10 m/s and 30°, so that $\Delta z=-2$ m and $w$ is 5 m/s. The root is √(25 + 2 × 1.62 × 2) = 5.61 m/s. The time is (5 + 5.61)/1.62 = 6.55 s, and the distance is 8.66 × 6.55 = 56.7 m. The same steps at 60° give 10.92 s and 54.6 m. The two grains no longer share a landing. Level ends made the tie.

### Use a clock to recover the launch

<a id="theory-24.1.2-p9"></a>
On level ground the flight times of our two 10 m/s grains differ by 4.5 s, so a watch good to 1 s picks the angle. What if the speed is unknown? Divide the distance by the time for the horizontal part of the velocity. For the vertical part, set $z=\Delta z$ at $t=T$ in [Equation 24.1.2.1](#theory-24.1.2-eq1) and divide by $T$.

<a id="theory-24.1.2-eq4"></a>
[Equation 24.1.2.4](#theory-24.1.2-eq4) · Speed and angle from one timed hop

$$
\begin{aligned}
v\cos\theta&=\frac{X}{T},\\
v\sin\theta&=\frac{gT}{2}+\frac{\Delta z}{T}.
\end{aligned}
$$

<a id="theory-24.1.2-p10"></a>
Check it on the low grain. Its ends are level, so $\Delta z=0$. The equation gives 53.46/6.17 = 8.66 m/s across and 1.62 × 6.17/2 = 5.00 m/s up. The two parts are the sides of a right triangle. The speed is its long side, √(8.66² + 5.00²) = 10.0 m/s. The angle has tangent 5.00/8.66, so it is 30°. Distance and time cannot say whether the grain flew north or east. The bearing from start to landing supplies that and completes the velocity.

<a id="theory-24.1.2-p11"></a>
Now change one thing. Suppose the same distance and time came from a grain that began free flight 1 m *above* its landing point. Then $\Delta z/T$ = −1/6.17 = −0.16 m/s, which leaves 4.84 m/s up. Starting higher, the grain needed less upward speed to stay up as long. Landing uphill reverses the sign.

### Try a new hop

<a id="theory-24.1.2-p31"></a>
A new grain lands 53.46 m away on level ground, under gravity alone. The watch started when the push ended, and it reads 8.1 s. Take the distance as exact and let the only timing error come from rounding, so the true time lies between about 8.05 and 8.15 s. Which conclusions hold for *every* time in that interval? Was this grain slower than our two 10 m/s grains? Did it leave above or below 45°? To settle the angle, find the time at which the upward and horizontal parts are equal. To settle the speed, combine the largest value each part could have. Then run this block in the same Python session as the first, which supplies NumPy and gravity. It tries three of the possible times.

```python
landing_distance = 53.46  # m, level with the launch point
for flight_duration in (8.06, 8.10, 8.14):  # s, all shown as 8.1 s
    recovered_horizontal = landing_distance / flight_duration  # m/s
    recovered_vertical = gravitational_acceleration * flight_duration / 2
    recovered_speed = np.hypot(recovered_horizontal, recovered_vertical)
    recovered_angle = np.degrees(
        np.arctan2(recovered_vertical, recovered_horizontal)
    )
    print(
        f"{flight_duration:.2f} s, watch {flight_duration:.1f} s: "
        f"{recovered_speed:.2f} m/s at {recovered_angle:.1f} degrees"
    )
```

```text
8.06 s, watch 8.1 s: 9.31 m/s at 44.5 degrees
8.10 s, watch 8.1 s: 9.31 m/s at 44.8 degrees
8.14 s, watch 8.1 s: 9.31 m/s at 45.1 degrees
```

<a id="theory-24.1.2-p32"></a>
The grain was slower than 10 m/s throughout the interval. Even the largest horizontal speed (53.46/8.05) and the largest vertical speed (1.62 × 8.15/2), taken together, give less than 9.37 m/s. The side of 45° stays open. The two parts are equal when $X/T=gT/2$, or $T=\sqrt{2X/g}=8.12$ s, and the reading allows times on both sides. **If gravity acts alone, the watch settles the speed comparison and leaves the side of 45° open.** A finer clock would help only if the distance is good enough too. An error of 0.5 m moves the dividing time by about 0.04 s.

### Was gravity really alone?

<a id="theory-24.1.2-p12"></a>
One distance and one time always give *some* velocity, even if gas or an electric field was still pushing. Two endpoints cannot test whether gravity acted alone. Frames in between can. Put the distance, height change and time of an early frame into [Equation 24.1.2.4](#theory-24.1.2-eq4), then use [Equation 24.1.2.1](#theory-24.1.2-eq1) to predict a later one. Keep the acceleration fixed at 1.62 m/s² downward and none sideways. A curve free to choose its own acceleration could absorb a steady extra force and hide it.

<a id="theory-24.1.2-p41"></a>
For the new hop, use the two ends to predict the middle. A frame halfway through the flight will test that prediction. A camera shows two events, the grain clearing level ground and the grain landing level with that point 53.46 m away. They are exactly 8.10 s apart. Start the clock at the first, which we can see. We cannot see whether every push ended there. Gravity alone is now a hypothesis. Compare it with two rivals, each adding a steady 0.40 m/s² for the whole flight. One adds it downward. The other adds it backward, against the horizontal direction of travel. The number is made up, not an estimate for the Moon.

<a id="theory-24.1.2-p42"></a>
Take the downward rival first. The horizontal part is still 53.46/8.10 = 6.60 m/s. The climb still ends halfway, at 4.05 s, but the downward acceleration is now 2.02 m/s². The grain must start upward at 2.02 × 4.05 = 8.18 m/s, where gravity alone needs 6.56. The backward rival leaves the upward part at 6.56 m/s. It takes 0.40 × 8.10 = 3.24 m/s off the horizontal speed during the flight. To average 6.60 m/s, the grain must start faster by half of that, at 8.22 m/s.

| Extra acceleration (m/s²) | Launch speed (m/s) | Height at 4.05&nbsp;s (m) | Distance at 4.05&nbsp;s (m) |
| ---: | ---: | ---: | ---: |
| none | 9.31 | 13.29 | 26.73 |
| 0.40 down | 10.51 | 16.57 | 26.73 |
| 0.40 backward | 10.52 | 13.29 | 30.01 |

<a id="theory-24.1.2-p43"></a>
With either rival, the ranking flips. The grain is now *faster* than 10 m/s, although all three accounts share the same ends and the same time. One frame at the midpoint separates them if we read it both ways. The downward rival is 3.28 m higher than gravity alone. The backward rival is at the same height but 3.28 m farther along, so **height alone would miss it**. Readings good to 0.5 m either way keep the three apart. At 2 m either way, some readings would fit more than one. The timing of the frame matters too. Near the top, 0.1 s early or late changes the height by only about 1 cm, but it changes the distance by 0.66 m.

<a id="theory-24.1.2-p44"></a>
Suppose the frame puts the grain 16.6 ± 0.5 m up and 26.7 ± 0.5 m along. Once timing, camera scale and viewing direction are checked, gravity alone is ruled out for this flight. A steady extra 0.40 m/s² downward fits, though more frames are needed to test whether it stayed steady. **That tests the acceleration. It does not identify the force.** An electric force could add it, and so could gas pushing down. A frame that matched gravity alone would exclude both rivals but not a weaker push. An extra 0.05 m/s², for example, moves the midpoint by only 0.41 m. A push toward or away from the camera needs a second view.

### One velocity, several causes

<a id="theory-24.1.2-p13"></a>
Now suppose we saw where free flight began, know the height change and bearing, and found no sign of another force. We then know the velocity at $t=0$, within the measurement uncertainty. We do not know how the grain got it, because different histories of push and grip can end in the same velocity. To name the cause, look for evidence from *before* the clock starts.

| Push | When the clock starts | Evidence for the cause |
| --- | --- | --- |
| Impact | When the grain clears the disturbed bed and loses its last contact | A new crater, or an impact recorded at that time |
| Boot | When the boot and other grains no longer push | Film that shows the kick |
| Exhaust | When the gas no longer changes the motion measurably, often above the ground | Engine timing and dust moving outward from the nozzle |
| Electric force | When the field no longer changes the motion measurably | Charge and field measured with the motion |

<a id="theory-24.1.2-p14"></a>
The Apollo 11 crew could watch the boot case. Kicked soil flew outward, most of it seemed to leave at one angle and speed, and much of it landed at one distance without settling slowly [[2]](#apollo "NASA SP-214 (1969) · p. 37 · Most kicked particles with the same departure angle and velocity, landing at similar distances, with no slowly settling cloud."). They could see the kick and the paths. As our two grains prove, the landing distance alone would not have shown a common angle.

<a id="theory-24.1.2-p15"></a>
Impacts need no people. A meteoroid strikes, the soil around it is thrown out, and most of that soil is too slow to escape and falls back [[1]](#guide "Abel et al. (2023) · Appendix A.5.5.2, p. 55 · Impact ejecta on ballistic paths, most of it too slow to overcome lunar gravity."). A dust detector in lunar orbit found a very thin cloud that thickened when the Moon crossed known meteoroid streams, and its team identified the grains as impact ejecta [[6]](#ladee "Elphic et al. (2015) · p. 1, Lunar Exospheric Dust · A tenuous cloud of ballistic impact ejecta, denser during meteoroid streams."). The match in timing supports impacts as a source of the *cloud*. It cannot say what launched any *one* grain. A boot can kick up dust during a meteoroid stream too.

### Could charge lift dust?

<a id="theory-24.1.2-p16"></a>
The last push in the table comes from an electric field. By day, ultraviolet sunlight knocks electrons out of the lunar surface and leaves it positively charged [[1]](#guide "Abel et al. (2023) · Appendix A.5.2.2, p. 51 · Photoelectron emission leaves the day side with a positive potential."). In a laboratory experiment, insulating grains hopped under ultraviolet light or when an energetic electron beam struck the bed. Thermal plasma alone produced no motion even with a similar electric field above the surface [[7]](#wang "Wang et al. (2016) · §3.1 and Fig. 3 · Dust motion with an electron beam or ultraviolet illumination and the thermal plasma control."). In that experiment, knowing the field above the bed was not enough to predict whether grains would move. What evidence would show that charge lifts grains on the Moon?

<a id="theory-24.1.2-p17"></a>
One clue was a glow above the lunar horizon. NASA’s dust guide says it has been attributed to lifted grains, most likely repelled by the charged surface [[1]](#guide "Abel et al. (2023) · Appendix A.5.2.4, p. 52 · Horizon glow attributed to levitated grains, most likely through electrostatic repulsion, and no terminator increase in LDEX."), but reports no agreement on their size or height [[1]](#guide "Abel et al. (2023) · Appendix A.5.5.2, p. 55 · Early estimates of centimeters above the surface, and no later consensus on the size and height of levitated particles."). Its main text goes further and says that dust charges and rises by day [[1]](#guide "Abel et al. (2023) · §5.2.2, p. 15 · Main text stating that dayside dust becomes positively charged and elevates from the surface."). One version of the idea could be tested from orbit. It put a dense cloud of lifted grains over the line between day and night. A detector crossing that line at heights of 3 to 250 km found no sign of the cloud within its sensitivity [[8]](#szalay "Szalay & Horányi (2015) · Abstract and §§2–4 · No electrostatic signature within the detector’s sensitivity at 3 to 250 km over the terminator."). That counts against a dense cloud at that place and height. A cloud spread evenly around the Moon need not thicken at the line, and hops below 3 km pass beneath the search. None of these observations traces a charged grain from its point of release, so **we treat electric lofting on the Moon as a hypothesis**.

<a id="theory-24.1.2-p18"></a>
Charge also limits our equations. If an electric force remains appreciable, [Equation 24.1.2.1](#theory-24.1.2-eq1) fails, and small grains may be the most exposed. For an idealized guide, take isolated conducting spheres of equal density in the same uniform field, all at the same potential relative to their surroundings. The [potential of an isolated sphere](../grains/radiation-forces.md#theory-22.2.2-p10) relative to its surroundings is proportional to charge divided by radius. At fixed potential, charge therefore grows in proportion to radius. The electric force grows with size, while weight grows with size cubed, so a sphere one tenth as wide gets a hundred times the electric acceleration. Lunar grains need not conduct, and grains in contact share charge differently, so that factor is not a prediction for the Moon.

### How far can dust travel before the view clears?

<a id="theory-24.1.2-p19"></a>
After the Apollo 11 engine stopped, the crew saw no lingering cloud [[2]](#apollo "NASA SP-214 (1969) · p. 36 · No lingering cloud of dust observed after engine shutdown."). Did the dust land nearby? A later review reasoned that, without air, dust does not stay suspended and so travels only locally [[3]](#gaier "Gaier (2005) · p. 2 · No suspension without an appreciable atmosphere, and the inference that dust transport is local."). The crew thought the exhaust dust went over the horizon at high speed [[2]](#apollo "NASA SP-214 (1969) · p. 35 · Crew impression of dust travelling a great distance, over the horizon, at a high velocity."). They could only estimate the distance. Can a grain that is gone in seconds still travel far?

<a id="theory-24.1.2-p20"></a>
Try a thought experiment on level ground. A grain starts free flight at ground level at 100 m/s, just 1° above the horizontal. [Equation 24.1.2.2](#theory-24.1.2-eq2) gives a peak of 0.94 m, a landing 215 m away, and a flight of only 2.2 s. Now start its free flight 1 m higher. [Equation 24.1.2.9](#theory-24.1.2-eq9), with $\Delta z=-1$ m and the full value of $w=100\sin1^\circ$ m/s, gives 2.6 s and a distance of 262 m. These numbers do not test the crew’s impression of the horizon. They show that a short time in view allows a long distance. **The missing cloud limits how long dust hangs in view. Speed, angle and starting height set how far it goes.**

<a id="theory-24.1.2-p21"></a>
What is missing is a *sustained carrier*. On Earth, air keeps acting on a grain after launch. Fine grains soon settle at a slow, steady speed that depends on their size, and wind can carry them for days. The Moon’s gas is so thin that even grains smaller than a micrometer do not stay suspended [[3]](#gaier "Gaier (2005) · p. 2 · At about 1e-12 torr even submicron particles do not stay suspended."). With no gas there is [no drag and no terminal speed](../properties/drag-inertia-settling.md#theory-3.3.3-p11). Rocket exhaust can carry dust, but only while and where it blows.

### Must it come back?

<a id="theory-24.1.2-p22"></a>
How fast must a grain be to leave for good? So far the ground has been flat and gravity constant. That works while $v^2$ is small compared with $gR$, where $R=1737.4$ km is the Moon’s radius [[5]](#moon "NASA NSSDCA Moon Fact Sheet · Bulk parameters · Volumetric mean radius 1737.4 km."). The ratio is about 0.00004 at 10 m/s and 0.004 at 100 m/s. At 2 km/s it is 1.4, and [Equation 24.1.2.2](#theory-24.1.2-eq2) no longer applies. The ratio is a guide to scale, not an error estimate.

<a id="theory-24.1.2-p23"></a>
For fast grains, change the model. Treat the Moon as an isolated, smooth sphere that does not rotate. In this model $g$ is the gravity *at the surface*, and above it gravity falls with the square of the distance from the center. Measure $\theta$ from the local horizontal. To climb from the surface without limit, a grain must do work $gR$ per unit mass against gravity. Launched with some upward speed, it escapes if its kinetic energy at least matches that work. Setting $\tfrac12v^2=gR$ gives the *escape speed* $v_\text{esc}$, the lowest speed at which such a grain never comes back.

<a id="theory-24.1.2-eq5"></a>
[Equation 24.1.2.5](#theory-24.1.2-eq5) · Escape speed from the surface

$$
v_\text{esc}=\sqrt{2gR}\approx2.4\ \text{km/s}.
$$

<a id="theory-24.1.2-p24"></a>
The rounded inputs give 2.37 km/s, and NASA’s table lists 2.38 [[5]](#moon "NASA NSSDCA Moon Fact Sheet · Bulk parameters · Escape velocity 2.38 km/s."). For a close comparison use the unrounded $\sqrt{2gR}$. Our 10 m/s grains have 0.4% of it.

<a id="theory-24.1.2-p38"></a>
Why can a slower grain not climb partway and stay up? It has too little energy to climb without limit, so at some height its outward motion runs out. Gravity still pulls it inward there, and it starts down. Because gravity depends only on distance from the center, the grain passes each height on the way down as fast as it did on the way up. The way up began at the surface, so the way down reaches the surface. That argument needs a launch *from the surface* with some *upward* speed. A grain that starts free flight above the ground, moving sideways fast enough, can swing around the Moon and miss it without ever reaching escape speed.

<details class="theory-proof">
<summary>Show full derivation · Why slower grains must turn back (Equations 24.1.2.6–24.1.2.8)</summary>

<a id="theory-24.1.2-p25"></a>
Let $r$ be the grain’s distance from the Moon’s center. Outside the sphere gravity is $gR^2/r^2$, which equals $g$ at the surface. To climb, something must supply work against this pull. Let $s$ be the distance from the center at each point of a climb that starts at $s=r$ and goes on without limit. Add up the work per mass.

<a id="theory-24.1.2-eq6" tabindex="-1"></a>
[Equation 24.1.2.6](#theory-24.1.2-eq6) · Work to climb away from distance r

$$
\int_r^\infty\frac{gR^2}{s^2}\,ds=\frac{gR^2}{r} .
$$

<a id="theory-24.1.2-p26"></a>
From the surface, $r=R$, this is $gR$. Set the potential energy to zero far away, so that at $r$ it is $-gR^2/r$ per mass. No other force does work, so kinetic plus potential energy stays fixed in flight. Call the sum $E$. Gravity also points straight at the center, so it has no turning effect, or torque, about the center. The angular momentum per mass, $L$, therefore stays fixed too. It equals $r$ times the sideways speed. Let free flight start at distance $r_0$ from the center, with speed $v$ at angle $\theta$. That start sets both values.

<a id="theory-24.1.2-eq7" tabindex="-1"></a>
[Equation 24.1.2.7](#theory-24.1.2-eq7) · Values fixed when free flight starts

$$
\begin{aligned}
E&=\tfrac12v^2-\frac{gR^2}{r_0},\\
L&=r_0v\cos\theta .
\end{aligned}
$$

<a id="theory-24.1.2-p27"></a>
Split the kinetic energy into motion away from the center, at rate $\dot r$, and motion around it, at speed $L/r$. Then $E=\tfrac12\dot r^2+L^2/(2r^2)-gR^2/r$. Multiply by $2r^2$ and rearrange.

<a id="theory-24.1.2-eq8" tabindex="-1"></a>
[Equation 24.1.2.8](#theory-24.1.2-eq8) · When outward motion can stop

$$
(r\dot r)^2=2Er^2+2gR^2r-L^2 .
$$

<a id="theory-24.1.2-p28"></a>
Call the right side $f(r)$. For a launch from the surface, $r_0=R$. Then $E=\tfrac12v^2-gR$ and $L=Rv\cos\theta$, and substituting them gives $f(R)=R^2v^2\sin^2\theta$. Any upward speed makes this positive. If $E\ge0$, $f$ only grows as $r$ grows, so the outward motion never stops.

<a id="theory-24.1.2-p39"></a>
If $E<0$, the graph of $f$ against $r$ is a parabola that opens downward. It starts positive at $R$, so it crosses zero once beyond $R$, sloping down. Call that outer radius $b$. Near it, $f(r)$ is approximately $|f'(b)|(b-r)$. On the climb [Equation 24.1.2.8](#theory-24.1.2-eq8) gives $dt/dr=r/\sqrt{f(r)}$. This grows like $1/\sqrt{b-r}$ and still has a finite integral up to $b$. The grain reaches the top in finite time. To see why it turns, differentiate $\dot r^2=f(r)/r^2$ in time while $\dot r>0$. Cancel $\dot r$ and take the limit as $r$ approaches $b$. The radial acceleration tends to $f'(b)/(2b^2)<0$, so the grain starts moving inward. On the way down $f$ is positive all the way to $r=R$, and nothing stops the fall before the surface. For a surface launch the boundary between the two cases is $E=0$, which gives [Equation 24.1.2.5](#theory-24.1.2-eq5).

<a id="theory-24.1.2-p40"></a>
A start above the surface has $r_0>R$ in [Equation 24.1.2.7](#theory-24.1.2-eq7), and $f(R)$ can then be negative. Such a grain cannot get down to $r=R$. For example, a grain 100 km up can follow a circle with $E<0$. Equating the inward acceleration $v^2/r_0$ to gravity $gR^2/r_0^2$ gives the required horizontal speed, $\sqrt{gR^2/r_0}$, about 1.63 km/s. A horizontal launch *from* the surface has $f(R)=0$ and is a separate case. Between the circular speed $\sqrt{gR}$ and escape speed, it rises and then grazes the smooth sphere again after one revolution.

</details>

<a id="theory-24.1.2-p29"></a>
“Return” means a return to the Moon, not to the launch site. The energy test says *whether* a surface launch comes back. It does not say *where*. That takes the full orbit, and on a curved surface complementary angles need not give the same landing point. A grain just below escape speed can also travel so far out that the pull of the Earth and the Sun matters, and the isolated sphere is the wrong model.

<a id="theory-24.1.2-p33"></a>
Test yourself. A grain leaves the surface upward at 2 km/s. Does it return, and where? On an isolated, smooth Moon it returns, because 2 km/s is below escape speed. [Equation 24.1.2.2](#theory-24.1.2-eq2) cannot say where.

### Landing is not the end

<a id="theory-24.1.2-p30"></a>
Our calculations stop at first contact. Whether the grain stays is a separate question about *capture*. It may stick, lodge, bounce, roll or knock other grains loose. Adhesion, friction and shape stopped mattering when contact ended. Now they matter again. Fillets of fine soil lie against many lunar rocks, and the Apollo 11 geologists thought the rock sides had trapped slow grains thrown there from elsewhere [[2]](#apollo "NASA SP-214 (1969) · p. 49 · Rock sides as ballistic traps, with fillets probably formed by trapped low-velocity secondary particles."). A deposit therefore records arrival *and* capture. A bare patch does not prove that nothing landed.

### Back to the two grains

<a id="theory-24.1.2-p34"></a>
How could you tell the two grains apart? Time them. On level ground at 10 m/s, the one that lands after 10.7 s left at 60°.

> For a short hop under gravity alone, distance, height change and flight time give the starting speed and angle. The bearing of the landing point completes the velocity. Measure from the point where the last push ended. A frame in mid-flight, read for both height and distance, can reveal a large extra acceleration. To identify the cause, look for independent evidence. Film of a kick can show what launched one grain. A rise in dust counts during a meteoroid stream supports impacts as a source of the cloud. To test capture, watch what happens on contact.

<a id="theory-24.1.2-p35"></a>
On the Moon we seldom see a single grain fly. More often an instrument’s output changes, and we have to ask whether dust arrived, whether it stayed, and whether dust was the cause at all. What would a grain do to [a solar cell left on the Moon](apollo-surface-dust-observations.md#theory-24.2-p1)?

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="guide"></a>
[1] Phillip B. Abel et al. (2023). *Lunar Dust Mitigation: A Guide and Reference*, first edition (2021). NASA/TP-20220018746. [NASA record](https://ntrs.nasa.gov/citations/20220018746). §5.2.2, p. 15, Appendix A.2, p. 39, A.5.2.2, p. 51, A.5.2.4, p. 52, and A.5.5.2, p. 55. Return to [regolith](#theory-24.1.1-p1), [impact ejecta](#theory-24.1.2-p15), [surface charge](#theory-24.1.2-p16) or [the horizon glow](#theory-24.1.2-p17).

<a id="apollo"></a>
[2] NASA (1969). *Apollo 11 Preliminary Science Report*. NASA SP-214. [NASA record](https://ntrs.nasa.gov/citations/19700000726). Crew observations, pp. 35–37, geologic setting, p. 49, and soil mechanics, pp. 94, 96 and 105–106. Return to [cohesion](#theory-24.1.1-p3), [the first sighting](#theory-24.1.1-p4), [the onset height](#theory-24.1.1-p5), [soil on the suits](#theory-24.1.1-p6), [kicked soil](#theory-24.1.2-p14), [the missing cloud](#theory-24.1.2-p19) or [rock fillets](#theory-24.1.2-p30).

<a id="gaier"></a>
[3] James R. Gaier (2005). *The Effects of Lunar Dust on EVA Systems During the Apollo Missions*. NASA/TM-2005-213610. [NASA record](https://ntrs.nasa.gov/citations/20050160460). P. 2, and p. 34, which reprints the Apollo 14 Mission Report, p. 9-11. Return to [fabric and metal](#theory-24.1.1-p6), [the local inference](#theory-24.1.2-p19) or [suspension](#theory-24.1.2-p21).

<a id="grossman"></a>
[4] J. J. Grossman, J. A. Ryan, N. R. Mukherjee and M. W. Wegner (1970). Microchemical, microphysical and adhesive properties of lunar material. *Proceedings of the Apollo 11 Lunar Science Conference* 3, 2171–2181. [Scan at ADS](https://articles.adsabs.harvard.edu/pdf/1970LPSC....1.2171G). Method, p. 2171, sample, p. 2172, and forces, p. 2173. Return to [the vacuum test](#theory-24.1.1-p8).

<a id="moon"></a>
[5] NASA Space Science Data Coordinated Archive. [Moon Fact Sheet](https://nssdc.gsfc.nasa.gov/planetary/factsheet/moonfact.html), updated 11 January 2024. Bulk parameters. The hop, its inverse and the return condition are our own derivations from these values. Return to [gravity](#theory-24.1.2-p2), [the radius](#theory-24.1.2-p22) or [the escape speed](#theory-24.1.2-p24).

<a id="ladee"></a>
[6] R. C. Elphic et al. (2015). LADEE Science Results and Implications for Exploration. Abstract, Annual Meeting of the Lunar Exploration Analysis Group, Columbia, Maryland, 20–22 October. [NASA record](https://ntrs.nasa.gov/citations/20160000571). P. 1. Return to [the orbiting detector](#theory-24.1.2-p15).

<a id="wang"></a>
[7] X. Wang, J. Schwan, H.-W. Hsu, E. Grün and M. Horányi (2016). Dust charging and transport on airless planetary bodies. *Geophysical Research Letters* 43, 6103–6110. [doi:10.1002/2016GL069491](https://doi.org/10.1002/2016GL069491). §3.1 and Fig. 3. Return to [laboratory launch](#theory-24.1.2-p16).

<a id="szalay"></a>
[8] J. R. Szalay and M. Horányi (2015). The search for electrostatically lofted grains above the Moon with the Lunar Dust Experiment. *Geophysical Research Letters* 42, 5141–5146. [doi:10.1002/2015GL064324](https://doi.org/10.1002/2015GL064324). Abstract and §§2–4. Return to [the search from orbit](#theory-24.1.2-p17).

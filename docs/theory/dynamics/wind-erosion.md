---
theorySection: true
theorySymbols:
  u: local-friction-velocity@theory-12.1.1-p4
  κ: local-karman-constant@theory-12.1.1-p3
  U: local-wind-speed@theory-12.1.1-p5
  z: local-height@theory-12.1.1-p5
  τ: local-push@theory-12.1.1-p1
  ρ: local-air-density@theory-12.1.1-p4
  Q: local-sand-flux@theory-12.1.1-p13
  C: local-flux-constant@theory-12.1.1-p14
  g: local-gravity@theory-12.1.1-p14
  K: local-flux-factor@theory-12.1.2-p6
  m: local-mean-wind@theory-12.1.2-p6
  s: local-wind-spread@theory-12.1.2-p6
  b: local-stop-speed@theory-12.1.2-p6
  P: local-moving-share@theory-12.1.2-p6
  p: local-bell-curve@theory-12.1.2-p6
  S: local-loose-store@theory-12.1.2-p12
  q: local-hourly-loss@theory-12.1.2-p12
  n: local-hour-number@theory-12.1.2-p12
  w: local-soil-water@theory-12.1.2-p17
description: See why a gusty hour can move sand when a steady hour with the same mean wind moves none, and why a crusted field beside a sandy one soon runs out.
---

# 12.1 Wind stress and soil supply

<a id="theory-12.1"></a>
<a id="theory-12.1-fig1"></a>
![Two scenes, one above the other. In both, the same dial reads a mean of 8 m/s. Above, four wind arrows are equal in length, and the grains and a small pile of sand lie still. Below, the arrows are long, short, long and short. Under the long ones grains hop low over the ground, and under the short ones they rest. The pile has moved downwind, and a dashed outline marks where it was.](../../images/wind-erosion/toc.svg)

<a id="theory-12.1-p1"></a>
Two hours pass over the same dry, sandy field. In both of them the wind averages 8 m s⁻¹ at a height of 2 m. In the first hour it blows evenly, and not a grain moves. In the second it rises to 9 and drops to 7, minute by minute, and 19 kg of sand cross every metre along the field’s edge. Why can a gust matter more than the mean wind? And why does the field next door, under the same gusts, give nothing by the third hour?

## Knowledge graph

<a id="theory-12.1-fig2"></a>
<img src="../../images/wind-erosion/graph.svg" width="440" alt="A map around one question: does the sand move? The centre is a scale of push on the ground from 0 to 0.2 pascal, with one column for sand at rest and one for sand already moving. Above the start line, 0.150, both move. Below the stop line, 0.100, both are still. Between the lines sand stays as it was: at rest it stays still, moving it keeps moving. A steady wind of 8 metres a second pushes with 0.125, inside that band. Above the centre, the ground slows the wind and takes its push, which grows as wind squared: 0.096, 0.125 and 0.159 pascal at 7, 8 and 9 metres a second. The rough ground also stirs up gusts. A bell curve of wind with a mean of 8 has 18 percent of the time above the start speed of 8.75, so gusts reach over the start line. Below the centre, moving sand hits the bed and the impacts cut the push needed, from 0.150 to start to 0.100 to keep going. Water in the ground raises the start line from 0.150 to 0.332. At the bottom is the sand that passes each metre of width in an hour, starting from rest. A steady wind of 8 passes 0 kilograms. Gusty hours swap between 9 and 7 each minute, with the same mean of 8. In three of them deep sand passes 18.9 each hour. A crusted field with 30 kilograms of loose sand for each metre of width passes 18.9, then 11.1, then 0, because an empty store ends it." />

<a id="theory-12.1-p2"></a>
Start at the centre, with the band between the two lines. The scale is the wind’s push on each square metre of ground, in pascals. A push above the upper line starts the sand. A push below the lower line stops it. In the band between them the sand simply goes on with what it was doing.

<a id="theory-12.1-p3"></a>
The groups around the centre say what moves the push or the lines. §12.1.1 explains the push and where the two lines come from. §12.1.2 adds gusts, and then the ground, which can run out of loose grains or hold them with water. Damp on the map means 1% more water by mass than the ground holds tightly. All numbers on the map belong to a case we made up, with a start and a stop close to those measured on three sandy coasts. The bars at the bottom are for our tidy gusty hour of 9 and 7. The bell curve is for ordinary air, which §12.1.2 adds.

<a id="theory-12.1.1"></a>
## 12.1.1 Friction velocity and thresholds

### The ground slows the wind, and the wind pushes back

<a id="theory-12.1.1-p1"></a>
Close to the ground the wind is slower than higher up, because the ground holds it back. Whatever slows the wind is itself pushed along. This push on each square metre of ground is the *wind stress* $\tau$, in pascals. It is what sand feels, so we need it and not just the wind speed. At sea we asked [how much of the surface turns white](../marine/wave-breaking.md#theory-11.1-p1) at a given wind speed. Here we need to know whether the sand was already moving.

<a id="theory-12.1.1-p4"></a>
The push is often written as a speed. With $\rho$ the density of the air, here 1.2 kg m⁻³, the *friction velocity* $u_*$ is defined by [[1]](#sp "Seinfeld & Pandis (2016) · §16.5.1, p. 693 · The friction velocity is the square root of the surface stress over the air density.")

<a id="theory-12.1.1-eq1"></a>
[Equation 12.1.1.1](#theory-12.1.1-eq1)

$$
\tau=\rho\,u_*^2.
$$

<a id="theory-12.1.1-p2"></a>
Nothing in the air moves at this speed. It is the stress in other units, and [§7.2](boundary-layer.md#theory-7.2.2-p16) used it to say how strongly wind stirs the air.

<a id="theory-12.1.1-p5"></a>
How do we get it from an ordinary wind reading? Over flat, bare ground, in air that is neither heated nor cooled from below, the mean wind $U$ grows with the logarithm of the height $z$ [[1]](#sp "Seinfeld & Pandis (2016) · §16.5.2, p. 695, Eq. 16.121 · Friction velocity from the mean wind at one reference height and the roughness length, for neutral air.").

<a id="theory-12.1.1-eq2"></a>
[Equation 12.1.1.2](#theory-12.1.1-eq2)

$$
U=\frac{u_*}{\kappa}\,\ln\frac{z}{z_0}.
$$

<a id="theory-12.1.1-p3"></a>
Here $\kappa=0.4$ is the von Kármán constant. The *roughness length* $z_0$ is the height at which this formula brings the wind down to zero. Ground that grips the wind harder has a larger one. It is not the height of a grain. We take 0.1 mm for our smooth sand, and then the friction velocity is 4% of the wind at 2 m. At 8 m s⁻¹ it is 0.32 m s⁻¹, and the push is 0.125 Pa. That is about the weight of a sheet of tissue paper lying on the ground.

<a id="theory-12.1.1-p6"></a>
The push grows as the square of the wind. A wind of 9 pushes 1.27 times as hard as a wind of 8. This alone favours gusts a little, because 9 adds more push than 7 takes away. But in our gusty hour the mean push is only 2% greater than in the steady one. That can’t be why one hour moves 19 kg and the other none.

### One push starts the sand, a weaker one keeps it going

<a id="theory-12.1.1-p7"></a>
A grain lies in a pocket between its neighbours. Its weight and a slight stickiness hold it there. Raise the wind slowly and nothing happens at first, until the push passes a certain value and grains begin to roll and hop. Such a value, where the behaviour switches, is a *threshold*. We set it at 0.150 Pa. By [Equation 12.1.1.2](#theory-12.1.1-eq2) that is a wind of 8.75 m s⁻¹ at 2 m.

<a id="theory-12.1.1-p8"></a>
Now lower the wind again. You might expect the sand to stop at 8.75. It goes on. A hopping grain picks up speed in the wind, lands hard and knocks other grains loose. Once this is under way, the air only has to keep the hoppers moving and no longer has to pull resting grains out of their pockets. On Earth the impacts are the more effective way to free a grain, so a weaker push is enough [[2]](#kok "Kok et al. (2012) · §2.1.1, p. 10 of the preprint · The impact threshold is lower than the fluid threshold on Earth, because impacts pass momentum to the bed more efficiently than drag does."). We let the sand stop at 0.100 Pa, a wind of 7.15 m s⁻¹.

<a id="theory-12.1.1-p9"></a>
So there are two thresholds, the *start* and the *stop*. In the literature they are the fluid threshold and the impact threshold. On three sandy coasts, in Brazil and California, the start lay between 0.125 and 0.168 Pa and the stop between 0.088 and 0.111 [[3]](#mk18 "Martin & Kok (2018) · Table 1, p. 5 of the preprint · Fluid and impact threshold stresses at Jericoacoara, Rancho Guadalupe and Oceano, from the share of time in which sand moved."). Each stop was two thirds to three quarters of its start.

### Between the two, sand remembers

<a id="theory-12.1.1-p10"></a>
Our 8 m s⁻¹ lies between the two thresholds. What does it do to the sand?

<a id="theory-12.1.1-p11"></a>
That question has no answer until you say what the sand was doing before. If it lay still, it stays still, because 0.125 Pa cannot start it. If a gust has just set it hopping, 0.125 Pa is enough to keep it hopping, for as long as grains keep arriving from upwind. The same wind over the same field moves nothing in one case and 16 kg per metre of width each hour in the other.

| Push of the wind | Sand at rest | Sand already moving |
| --- | --- | --- |
| Above the start | starts | keeps moving |
| Between the two | stays at rest | keeps moving |
| Below the stop | stays at rest | stops |

<a id="theory-12.1.1-p12"></a>
A wind tunnel shows the part that arriving grains play. With sand fed in at the upwind end, grains kept moving down to about 0.7 of the push that starts them. Without the feed the same winds moved little or nothing [[4]](#carneiro "Carneiro, Rasmussen & Herrmann (2015) · p. 6, Figs. 5a and 6 · Sand flux with and without upwind feeding, for 180 µm sand. Without feeding, bursts ended when the wind fell to 0.94 of its starting value."). So the memory needs a long sandy surface upwind. On a short patch the sand stops almost as soon as the wind falls below the start. We assume that one gust can set off a long surface, which the tunnel did not test.

### How much sand moves

<a id="theory-12.1.1-p13"></a>
Let $Q$ be the *sand flux*, the mass that crosses a line one metre wide in one second. It runs along the ground, unlike the upward fluxes of [§7.2](boundary-layer.md). Field measurements fit a simple rule. While sand moves, the flux grows in proportion to the push above the stop value [[5]](#mk17 "Martin & Kok (2017) · Published Eq. 10; p. 5–6, Eq. 3 and text of the preprint · Saltation flux linear in the stress above the impact threshold, with a constant of 6.1 ± 0.4 for three sites. Stress averaged over 30 minutes.").

<a id="theory-12.1.1-eq3"></a>
[Equation 12.1.1.3](#theory-12.1.1-eq3)

$$
Q=C\,\frac{u_{*\text{stop}}}{g}\,(\tau-\tau_\text{stop}).
$$

<a id="theory-12.1.1-p14"></a>
The constant $C=6.1$ has no units and is not a concentration, $g$ is gravity, and $u_{*\text{stop}}=0.289$ m s⁻¹ is the friction velocity at the stop. The rule was fitted to averages over half an hour. We use it from minute to minute, and we also take the push from the wind of a single minute, though [Equation 12.1.1.2](#theory-12.1.1-eq2) describes a longer average. Both are simplifications. The sand itself is quick enough, because it follows a change of wind within about a second [[2]](#kok "Kok et al. (2012) · §2.3, p. 23 of the preprint · The flux responds to changes in wind in about a second.").

<a id="theory-12.1.1-p15"></a>
Now do the two hours by hand. At 9 m s⁻¹ the friction velocity is $0.0404\times9=0.3636$ m s⁻¹ and the push is $1.2\times0.3636^2=0.1586$ Pa. With $g=9.81$ m s⁻² and the stop at $\tau_\text{stop}=0.100$ Pa the flux is $6.1\times0.289/9.81\times(0.1586-0.1000)=0.0105$ kg m⁻¹ s⁻¹, or 10.5 g each second. The other winds go the same way.

| Wind at 2 m, m s⁻¹ | Push, Pa | Sand from rest | Flux, g m⁻¹ s⁻¹ |
| ---: | ---: | --- | ---: |
| 7 | 0.096 | still | 0 |
| 8 | 0.125 | still | 0 (4.5 if already moving) |
| 9 | 0.159 | moves | 10.5 |

<a id="theory-12.1.1-p16"></a>
The steady hour stays at 0.125 Pa, below the start, and moves nothing. In the gusty hour each minute at 9 starts the sand and each minute at 7 stops it. The memory adds nothing here, because 7 is below the stop. Thirty minutes at 10.5 g each second make 18.9 kg for every metre of width. On a field 100 m wide that is almost two tonnes, from an hour whose mean wind could not lift one grain. This tidy contrast depends on our two thresholds. With those of the three coasts, [only one tells the same story](#theory-12.1.2-p8). Ordinary gusts, which come next, move sand on all three when the mean wind is just below the start.

<details class="theory-proof">
<summary>Show full derivation · From wind to push to flux</summary>

<a id="theory-12.1.1-p17"></a>
For [Equation 12.1.1.2](#theory-12.1.1-eq2), suppose that close to the ground the stress is the same at every height, so that $u_*$ is too. The only length that an eddy at height $z$ can feel is then $z$ itself, because the eddies cannot be larger than their distance from the ground. A change of wind with height has the units of a speed over a length, so it has to be $dU/dz=u_*/(\kappa z)$ with a pure number $\kappa$ that must be measured. Adding this up from the height $z_0$, where the logarithm puts the wind at zero, gives the law. Heating from below or cooling adds a second length, the [Obukhov length](boundary-layer.md#theory-7.2.2-p16), and bends the profile. In our case it is neutral, or $z$ is small beside that length.

<a id="theory-12.1.1-p18"></a>
With $z=2$ m and $z_0=10^{-4}$ m, $\ln(z/z_0)=9.90$ and $u_*=0.0404\,U$. Combining the two equations,

<a id="theory-12.1.1-eq4" tabindex="-1"></a>
[Equation 12.1.1.4](#theory-12.1.1-eq4) · Push from the wind at 2 m

$$
\tau=\rho\left(\frac{\kappa\,U}{\ln(z/z_0)}\right)^2=0.00196\ \text{Pa}\left(\frac{U}{1\ \text{m s}^{-1}}\right)^2.
$$

<a id="theory-12.1.1-p19"></a>
The start at 0.150 Pa has $u_*=0.354$ and $U=8.75$ m s⁻¹, the stop at 0.100 Pa has 0.289 and 7.15. In [Equation 12.1.1.3](#theory-12.1.1-eq3) the units are (m s⁻¹)/(m s⁻²) × Pa, which is kg m⁻¹ s⁻¹. At the start it is already 9.0 g m⁻¹ s⁻¹, so the flux jumps when the sand sets off and fades to nothing as the wind falls to the stop.

<a id="theory-12.1.1-p20"></a>
Why is the flux a straight line in the stress? The usual argument goes like this [[5]](#mk17 "Martin & Kok (2017) · p. 11, Eqs. 7–13 of the preprint, and p. 7 · Derivation of the linear flux law. Constant grain speed is inferred from a hop height that does not change with wind."). In a steady state the hopping grains take up the push above the stop, and the bed takes up the rest. At the field sites the height of the hops hardly changed with the wind. That suggests that more wind means more grains in the air and hardly any faster ones. Both steps are approximations. In wind tunnels grains a few centimetres up do fly faster in stronger wind, and the push left at the bed falls somewhat below the stop [[2]](#kok "Kok et al. (2012) · §2.3.1, pp. 25–27 of the preprint, Figs. 2.10 and 2.11 · Surface stress below the impact threshold, and particle speeds measured at several friction velocities."). If each grain gains the same speed per hop and flies the same time, the mass in motion, and with it the flux, grows in proportion to $\tau-\tau_\text{stop}$. The three field sites gave 5.8, 5.9 and 7.3 for the constant, with 6.1 ± 0.4 for all of them [[5]](#mk17 "Martin & Kok (2017) · Table 1, p. 3, and p. 6 of the preprint · Site values 7.3 ± 0.9, 5.8 ± 0.5 and 5.9 ± 1.0."). Every kilogram in this section scales with it. The zeros do not.

<a id="theory-12.1.1-p21"></a>
We hold the roughness fixed. Hopping sand in fact slows the wind near the ground, much as extra roughness does. Strictly, the logarithmic law also holds for winds averaged over minutes and not for each second, so a push worked out from a momentary wind is an estimate.

</details>

<a id="theory-12.1.2"></a>
## 12.1.2 Gust statistics and supply limits

### Ordinary air is gusty enough

<a id="theory-12.1.2-p1"></a>
Our gusty hour was tidy, a minute at 9 and then a minute at 7. Real wind wanders all the time. How far it strays is told by its standard deviation. Near the ground, with no heating, a common estimate for the wind along its own direction is 2.5 times the friction velocity [[6]](#stull "Stull (2017) · §18.6.2, p. 707, Eq. 18.25a · Standard deviation of the along-wind speed in neutral air, close to the ground."). At a mean of 8 m s⁻¹ that is 0.8, so ordinary air often passes 8.75 without any squall. We let a computer draw 400 such hours, second by second.

<a id="theory-12.1.2-fig1"></a>
![Two charts. The left one has two parts that share five minutes of ordinary gusty air with a mean near 8 meters per second. The upper part is the wind speed, which swings between 6.0 and 10.7. Lines mark the start at 8.75, the stop at 7.15 and a steady 8 between them, which never reaches the start. The lower part is the sand on the move, in grams per meter of width each second. Sand starts when the wind crosses the upper line, keeps going while the wind falls below it, and stops at the lower line. It comes in five bursts, the first already under way at the left edge and the last still going at the right. The flow peaks at 22. The right chart shows the sand moved in an hour, in kilograms per meter of width, against the mean wind from 6 to 10. In steady wind that begins with sand at rest it is 0 up to 8.75, then jumps to 32. In gusty air it rises smoothly from almost 0 at 6. At a mean of 8, steady wind moves 0 and gusty air moves 14.2. Above 9 the two are nearly the same.](../../images/wind-erosion/charts.svg)

**Figure 12.1.2.1.** Made-up air with ordinary gusts. Left, five minutes from an average hour. Shaded bands mark the times when sand moves. Right, sand moved in an hour over each metre of width, starting from rest. A steady wind moves nothing until its mean reaches the start, and then 32 kg at once. Gusts smooth that jump into a curve. The dots mark a mean of 8 m s⁻¹.

<a id="theory-12.1.2-p2"></a>
Follow the wind on the left. When it crosses the upper line, the sand starts. It then drops back below that line, and the sand goes on until the wind touches the lower one. The wind is above the start for only 18% of the time, yet the sand is moving for about half of it, and an average hour carries 14 kg over each metre. Steady air with the same mean still carries none, because we let the sand start at rest. Had it already been moving, steady air would carry 16 kg, a little more than gusty air, because lulls stop the sand. So near the threshold a gust matters first because it *starts* the sand. If sand moved only while the wind was above the start, the hour would carry 7.5 kg. The rest of the 14 is sand that keeps going in weaker wind.

<a id="theory-12.1.2-p3"></a>
On the right the mean wind changes. Below about 6.5 m s⁻¹ gusts reach the start too rarely and briefly to move much sand. Near 8 they decide everything. At 9 the steady wind moves the sand by itself, and gusts add only 1%. So a gust matters more than the mean when the mean lies near the threshold. In a storm far above it, the mean tells you nearly all.

### An hourly mean hides the start

<a id="theory-12.1.2-p4"></a>
Many records keep only an hourly mean. Which threshold should you use with it? If you ask the mean to pass the start, a wind of 8 moves nothing, and the 14 kg are lost. If you ask it only to pass the stop, you get 16 kg, much closer. Part of that is luck. The mean hides the pauses, when the sand rests, and it hides the strong gusts, which carry the most. Here the two errors partly cancel. At a mean of 7.5 the same rule gives 6.5 kg where gusty air carries 4.9. Still, for sand flux averaged over half an hour the stop is the better choice [[3]](#mk18 "Martin & Kok (2018) · pp. 16–17 of the preprint · For sand flux over 30 minutes the impact threshold alone is sufficient, because most sand moves while transport is continuous. Both thresholds are needed for fast changes.").

<a id="theory-12.1.2-p5"></a>
It does not rescue every hour. At a mean of 7, below the stop, both rules say nothing moves, yet ordinary gusts still carry about 0.75 kg. You may put an average into a rule only if the rule is a straight line in the quantity you averaged, all the way through the hour. Our flux is a straight line in the push while sand moves, but a threshold puts a kink in it. An average taken across a kink [loses what happened above it](#theory-12.1.2-p7). The memory works the other way. Sand that a lull has stopped must wait for the next strong gust, and the mean does not see that wait. This is why the rule gave too much at 7.5.

<details class="theory-proof">
<summary>Show full derivation · Gusts above a threshold</summary>

<a id="theory-12.1.2-p6"></a>
First take a single threshold, the stop, at the wind speed $b=7.15$ m s⁻¹. While sand moves, [Equation 12.1.1.3](#theory-12.1.1-eq3) reads $Q=K(U^2-b^2)$, where $K$ gathers the constants and is 0.351 g s m⁻³. Let the momentary wind follow a bell curve with mean $m$ and standard deviation $s$. Write $P$ for the share of time above $b$, and $p$ for the height of the standard bell curve at $(b-m)/s$. With no flux at or below $b$, the average over the whole hour is

<a id="theory-12.1.2-eq1" tabindex="-1"></a>
[Equation 12.1.2.1](#theory-12.1.2-eq1) · Mean flux with one threshold

$$
\overline{Q}=K\left[(m^2+s^2-b^2)\,P+s\,(m+b)\,p\right].
$$

<a id="theory-12.1.2-p7"></a>
If the wind is always above $b$, then $P=1$ and $p=0$, and the mean flux is just the law applied to the mean of $U^2$, which is to say to the mean push. The kink does the rest. Below it the flux is zero and not negative, so slow moments do not cancel fast ones. For a mean of 8 and a spread of 0.81 the formula gives 18.2 kg an hour, and our 400 hours with the stop alone give 18.3. If sand moved only while the wind is above the start, with the flux still counted from the stop, they would give 7.5. With both thresholds they give 14.2, between the two. No formula of the wind’s distribution alone can give that last number, because between the thresholds the flux depends on the order of events.

<a id="theory-12.1.2-p8"></a>
Our air has one value each second, drawn from a bell curve, that forgets its past speed over about 10 s. Taking 3 to 100 s instead gives 13.9 to 14.5 kg. The spread matters more. At 1.5 and 3 friction velocities the hour carries 11.4 and 15.7 kg. So how long a gust lasts hardly changes the total for an hour. With the thresholds of Jericoacoara, Rancho Guadalupe and Oceano, ordinary air at 8.5, 8 and 7 m s⁻¹ in turn carries 18, 11 and 5 kg, where a steady wind from rest carries none. Our tidy hour is more delicate. With the thresholds of Jericoacoara a wind of 9 starts nothing, and with those of Oceano a steady 8 already does. Only those of Rancho Guadalupe give the same story, 0 against 16.5 kg. In most half-hours [at Oceano](#theory-12.1.2-p9) the standard deviation was 8 to 13% of the mean wind. Ours is 10%.

</details>

### On a real dune the gusts do not come alone

<a id="theory-12.1.2-p9"></a>
At Oceano, one of the three coasts, instruments on open dune sand recorded wind and moving sand many times a second in the spring of 2015 [[7]](#oceano "Martin et al. (2019) · Half-hour files of wind at 2 m and total sand flux, 15 May to 4 June 2015. Our own selection and averages."). This coast has its own stop and start, 6.7 and 8.0 m s⁻¹ at 2 m. In 45 of the half-hours the mean wind lay between them. Had it been steady and the sand at rest, nothing would have moved. Sand moved in 41 of them. This fits our picture, but it is not an independent test, because the thresholds were worked out from the same record.

<a id="theory-12.1.2-p24"></a>
So we asked something harder of the whole record. At the same mean wind, does the gustier half-hour move more sand? It does, but this record cannot show that the gusts are the reason. We wrote down how to pair the half-hours before we compared any sand. In 27 of 35 pairs the gustier one moved more, on average 10.7 against 7.8 g m⁻¹ s⁻¹. How large should the gap be if gusts alone made it? Both half-hours of a pair have gusts, and one has only a third more spread. With the wind of every two seconds, [Equation 12.1.1.3](#theory-12.1.1-eq3) gives only about a ninth of what we found. The rest must come from something else, or from chance.

<a id="theory-12.1.2-p29"></a>
Something else differed too. The instruments also measured the push itself, from the way eddies carry fast air down and slow air up, so here it need not follow from the mean wind. In the gustier half-hours it was 12% stronger, and that alone would give [nearly the whole gap](#theory-12.1.2-p28). Of the 35 pairs, 30 also join different days, when the sand may have been damper or coarser. Matched again within single days, 15 pairs showed no clear gap. Nor did the gap gather [below the start](#theory-12.1.2-p28), where gusts should matter most. So the dune shows that sand moves while the mean wind is below the start. It does not show how much of it the gusts account for, nor does it [prove a memory](#theory-12.1.2-p27).

<details class="theory-proof">
<summary>Show full derivation · The half-hours at Oceano</summary>

<a id="theory-12.1.2-p25"></a>
Of 120 half-hours on 12 days we dropped 11 with a mean wind below 5.5 m s⁻¹. Gustiness is the standard deviation of the wind averaged over 2 s, at 2.07 m. The published thresholds of 0.088 and 0.125 Pa, with a roughness of 0.1 mm and an air density of 1.22 kg m⁻³ at this site, are 6.68 and 7.96 m s⁻¹ at that height. The count of 45 half-hours was made after we had seen the results of the test. In 14 more the mean lay below the stop, and sand moved in 4. We count sand as moving if the average is above 0.01 g m⁻¹ s⁻¹.

| Average of 35 pairs | Gustier | Calmer |
| --- | ---: | ---: |
| Difference in mean wind, m s⁻¹ | 0.007 | |
| Standard deviation of the wind, m s⁻¹ | 0.98 | 0.73 |
| Mean push measured at 0.64 m, Pa | 0.153 | 0.136 |
| Sand flux, g m⁻¹ s⁻¹ | 10.7 | 7.8 |

<a id="theory-12.1.2-p26"></a>
Mean winds in a pair differ by at most 0.10 m s⁻¹ and gustiness by at least that. We took the pair with the largest difference in gustiness first, set both half-hours aside and repeated this until none was left. The gap in flux is the average over the 35 pairs,

<a id="theory-12.1.2-eq2" tabindex="-1"></a>
[Equation 12.1.2.2](#theory-12.1.2-eq2) · Extra sand in the gustier half-hour

$$
\overline{Q_\text{gustier}-Q_\text{calmer}}=2.95\ \text{g m}^{-1}\,\text{s}^{-1}.
$$

<a id="theory-12.1.2-p28"></a>
Its 95% interval runs from 0.35 to 4.85 when whole days are drawn again at random. We had also planned to split the pairs at the start speed. The gap is 1.7 for the 19 pairs below it, with an interval from −0.17 to 4.01, and 4.4 for the 16 above, from −2.26 to 11.1. Neither is clearly different from zero. Matching again within single days gives 15 pairs and a gap of 0.92, from −2.62 to 3.00, which rules out neither zero nor the full gap. [Equation 12.1.1.3](#theory-12.1.1-eq3) with the stop of this coast, 0.088 Pa, gives 0.33 from the two-second winds and 2.7 from the mean push. With its start and the memory as well, the winds give 0.37. We compared the pushes only after we had seen the gap. They do not settle what causes what. Rougher air can press harder on the ground, and moving sand slows the wind near the ground and can raise the push and the gustiness together.

<a id="theory-12.1.2-p27"></a>
Our second test left out one day at a time and predicted its sand from the other days. The mean wind alone did this as well as the full two-second record, with typical errors of 4.7 and 4.8 g m⁻¹ s⁻¹. By the rule we had written before, the answer is only partly yes. A third test asked whether sand that is already moving keeps going between the thresholds. It does. When the wind stayed in the band for six seconds, sand moved in the last two in 81% of cases if it had moved in the first two, and in 8% if not. But just below the band, where sand should stop, the figures were 62% and 1%. After allowing for the wind, the link was nearly as strong there. Gusts that the wind sensor missed would look the same, so this is no proof of a memory in the sand.

</details>

### The field next door runs out

<a id="theory-12.1.2-p10"></a>
So far the sand never ended. In a [surface inventory](surface-reservoirs.md#theory-5.4.3-p1) we have to say what can move. Here we count the loose sand by mass. That fits a dune. Many dry soils are different. Rain and drying can leave a *crust*, a skin of grains stuck together, sometimes with loose grains on top [[8]](#gillette "Gillette, Niemeyer & Helm (2001) · §2, p. 18,086 · Each crust period began with rain or snow that wetted the surface, followed by thorough drying."). Let the field next door be such a crust, 100 m long in the direction of the wind, with 300 g of loose grains on every square metre. That is a layer about 0.2 mm thick. For each metre of width it makes a store of 30 kg. Let the crust hold, let no sand blow in, and let the flux stay full until the last loose grain has gone. Now go back to our tidy hour of 9 and 7, and send it over both fields three times.

| Sand past the downwind edge, kg per metre of width | Hour 1 | Hour 2 | Hour 3 |
| --- | ---: | ---: | ---: |
| Deep loose sand | 18.9 | 18.9 | 18.9 |
| Crust with 30 kg of loose grains | 18.9 | 11.1 | 0 |

<a id="theory-12.1.2-p11"></a>
In the first hour you could not tell the two fields apart. By the third, one gives as much as ever and the other nothing, in the same wind. The first field is limited by the wind, the second by its *supply*. A forecast that knows only the wind gets the second field right once and wrong from then on.

<details class="theory-proof">
<summary>Show full derivation · Emptying a store</summary>

<a id="theory-12.1.2-p12"></a>
The store $S$ is the loose mass on a strip one metre wide along the whole field, here $0.3\ \text{kg m}^{-2}\times100\ \text{m}=30$ kg per metre. What crosses the downwind edge has left the store. If the wind can carry $q$ in each hour, the loss in hour $n$ is

<a id="theory-12.1.2-eq3" tabindex="-1"></a>
[Equation 12.1.2.3](#theory-12.1.2-eq3) · Loss from a finite store

$$
\min\left(q,\ \max\left[0,\ S-(n-1)\,q\right]\right).
$$

<a id="theory-12.1.2-p13"></a>
This assumes that the flux at the downwind edge stays full until the loose sand is gone, that none blows in, and that impacts do not break the crust. The first is reasonable, because the flux grows to its full value within about 1 to 20 m [[2]](#kok "Kok et al. (2012) · §2.2, p. 23 of the preprint · Distance over which the sand flux reaches its steady value, and the longer distance over which the wind adjusts."). The same page gives a second, slower change. Hopping sand roughens the ground, and the push goes on rising over about 100 m, the length of our field. We leave that out. The upwind edge empties first and the bare strip grows downwind. In a real field the flux fades as the grains thin out and does not end at one moment.

</details>

<a id="theory-12.1.2-p14"></a>
Nearly four years of measurements on the dry bed of Owens Lake in California show the same split. For the same wind, a crust with few loose grains passed about a fifth as much sand as loose ground. Four clean crusts passed almost none, even in very strong wind. But unbroken crusts with loose grains on them carried most of the sand that moved there, and one soft crust was mostly destroyed in a single storm [[8]](#gillette "Gillette, Niemeyer & Helm (2001) · p. 18,093; Tables 4 and 5, p. 18,094; pp. 18,096–18,097, Fig. 16 · Sand drift over crusted and loose ground at Owens Lake. The factor of five is our ratio of the fitted lines."). So “crusted” does not mean safe. Ask how many loose grains lie on the crust, and whether it will break.

### Damp grains hold on

<a id="theory-12.1.2-p15"></a>
Water raises the start. It forms small bridges between grains and pulls them together. A soil with clay binds some water so tightly that it makes no bridges [[9]](#fecan "Fécan, Marticorena & Bergametti (1999) · §2, p. 150 and Fig. 1 · Water wedges at the contacts of grains, and adsorbed water that grows with the clay content."). Beyond that amount, the first bit counts most. The first percent by mass raises the starting wind by about half, and the second by only about 15% more [[9]](#fecan "Fécan, Marticorena & Bergametti (1999) · p. 155, Eq. 15 · Ratio of wet to dry threshold friction velocity against gravimetric soil moisture above a clay-dependent value."). For our sand the first percent means [13 m s⁻¹](#theory-12.1.2-p17), and gusts of 9 no longer move a grain. These measurements do not say what water does to the stop.

<a id="theory-12.1.2-p16"></a>
Here the grains are still there and the wind still blows. They just cannot be started. A crusted field can be empty, a damp one is locked, and from the road both look calm.

<details class="theory-proof">
<summary>Show full derivation · Water and the start</summary>

<a id="theory-12.1.2-p17"></a>
Let $w$ here be the water in the soil in percent of the dry mass, not the vertical wind of §7.2, and $w'$ the part that it holds tightly. For clean sand $w'$ is zero. For a soil with 10% clay it is 1.8%. Wind-tunnel data for sands and soils follow [[9]](#fecan "Fécan, Marticorena & Bergametti (1999) · p. 154, Eq. 14 and p. 155, Eq. 15 · 140 data points, mean error 6.8%. The tightly held water grows with the clay content.") for $w$ above $w'$

<a id="theory-12.1.2-eq4" tabindex="-1"></a>
[Equation 12.1.2.4](#theory-12.1.2-eq4) · Start of damp soil

$$
\frac{u_{*\text{start,damp}}}{u_{*\text{start,dry}}}=\sqrt{1+1.21\,(w-w')^{0.68}}.
$$

<a id="theory-12.1.2-p18"></a>
With less water than $w'$ the start stays at its dry value. For $w-w'=1$ the ratio is 1.49, and the stress rises by its square, 2.21, to 0.33 Pa. That is 13.0 m s⁻¹ at 2 m. The data are for the start. They do not tell how the stop changes, which does not matter here because nothing starts.

</details>

### Try it

<a id="theory-12.1.2-p19"></a>
This program runs both hours over both fields, three times in a row. It gives each minute one wind speed and keeps one fact in memory, whether the sand is moving. The start and stop stay fixed as pushes in pascals. If your wind was read at another height, change `height`. At 10 m the same pushes need 10.2 and 8.3 m s⁻¹, not 8.75 and 7.15. The value of `rough` is for smooth, bare sand.

```python
import math

gust, lull = 9, 7  # m/s at the height below, a minute of each in turn
store = 30         # loose sand on the crusted field, kg per metre of width
water = 0          # % by mass, beyond what the soil holds tightly (raises the start only)
height, rough = 2, 0.0001  # height of the wind reading and roughness length, m

start = 0.150 * (1 + 1.21 * water**0.68)  # push that starts sand, Pa
stop = 0.100                              # push below which it stops, Pa

def three_hours(winds, loose):
    moving, moved = False, []
    for wind in winds * 3:
        push = 1.2 * (0.4 * wind / math.log(height / rough)) ** 2
        moving = push >= start or (moving and push > stop)
        flux = 6.1 * math.sqrt(stop / 1.2) / 9.81 * (push - stop) if moving else 0
        moved.append(min(60 * flux, loose))  # kg in this minute
        loose -= moved[-1]
    return [sum(moved[h:h + 60]) for h in (0, 60, 120)]

mean = (gust + lull) / 2
print(f"kg per metre of width, mean wind {mean} m/s")
for hour, winds in {"steady": [mean] * 60, "gusty": [gust, lull] * 30}.items():
    for field, loose in {"loose": math.inf, "crusted": store}.items():
        first, second, third = three_hours(winds, loose)
        print(f"{hour:7} {field:8} {first:6.1f} {second:6.1f} {third:6.1f}")
```

```text
kg per metre of width, mean wind 8.0 m/s
steady  loose       0.0    0.0    0.0
steady  crusted     0.0    0.0    0.0
gusty   loose      18.9   18.9   18.9
gusty   crusted    18.9   11.1    0.0
```

<a id="theory-12.1.2-p20"></a>
Now change the first lines, and guess each result before you run it. The sand always starts at rest. Set `gust, lull = 8.5, 7.5`. The mean is still 8, and nothing moves, because no gust reaches 8.75. Set them to `10, 6`. The loose field now gives 30.9 kg an hour, and the crusted one is empty before the first hour ends. Next try `9, 8`. A steady 8.5 still moves nothing, but now the sand keeps moving through every lull, and the loose field gives 27.1 kg an hour, where 9 and 7 gave 18.9. That is the memory at work. Last, go back to `9, 7` and set `water = 1`. Every row is zero.

### Back at the two fields

<a id="theory-12.1.2-p21"></a>
Why can a gust matter more than the mean wind? Because sand must be started, and near the threshold only a gust is strong enough to do it. Once grains hop, a weaker wind keeps them going. Then the ground decides how long that lasts. The field next door had only 30 kg of loose grains for each metre of width. The gusts took 18.9 of them in the first hour and the rest in the second, so the third brought nothing. Before you turn a wind record into moving sand, ask four questions.

| Ask | Why |
| --- | --- |
| Is the mean wind near the start? | In our made-up air gusts decide the outcome there, and hardly matter far above it. The dune record does not settle how much they add |
| Over what time was the wind averaged? | An hourly mean hides the start that a gust made. If it is all you have, compare it with the stop for a rough amount. In our air that was 15% too much at a mean of 8 and a third too much at 7.5. It cannot tell you whether sand moved |
| How much loose sand is there, and will the crust hold? | A small store empties, a broken crust refills it |
| Is the top layer damp? | Water raises the start, and the same gusts move nothing |

> Sand answers to the push of the moment and not to the average. Ask first whether a gust can start it, then whether the wind in between can keep it going, and then how much loose sand is left.

<a id="theory-12.1.2-p22"></a>
Particula’s [wind-driven emission](surface-emission.md#theory-gust-integration) follows a changing wind exactly through a threshold and stops when a patch is empty, so it can show the effect of gusts and of supply. By default each dust size has one threshold. Supply a common stop for the sand and a separate start for each patch to remember whether the sand was moving. The model counts the dust that rises. It assumes a continuing supply of hopping sand, and you must adjust the thresholds yourself for crust or water.

<a id="theory-12.1.2-p23"></a>
Everything we counted here was sand, hopping low and falling back within a second. None of it would reach a town downwind. The haze that does reach the town is made of far finer grains, and wind alone rarely lifts those [[2]](#kok "Kok et al. (2012) · §2.1.1, p. 13 of the preprint · The start threshold is lowest for grains of about 75 to 100 µm. Dust of 1 to 10 µm is only rarely lifted directly by wind."). So how does hopping sand put fine dust into the air? [Section 12.2](dust-emission.md#theory-12.2-p1) follows one landing grain.

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §16.5.1, p. 693, and §16.5.2, p. 695, Eq. 16.121. Return to [the friction velocity](#theory-12.1.1-p4) or [the wind profile](#theory-12.1.1-p5).

<a id="kok"></a>
[2] Jasper F. Kok, Eric J. R. Parteli, Timothy I. Michaels and Diana Bou Karam (2012). The physics of wind-blown sand and dust. *Reports on Progress in Physics* 75, 106901. [doi:10.1088/0034-4885/75/10/106901](https://doi.org/10.1088/0034-4885/75/10/106901). Pages of the [preprint](https://arxiv.org/abs/1201.4353), §2.1.1, pp. 10 and 13; §§2.2 and 2.3, p. 23; §2.3.1, pp. 25–27. Return to [the stop](#theory-12.1.1-p8), [the response](#theory-12.1.1-p14), [the straight line](#theory-12.1.1-p20), [the distance](#theory-12.1.2-p13) or [fine dust](#theory-12.1.2-p23).

<a id="mk18"></a>
[3] Raleigh L. Martin and Jasper F. Kok (2018). Distinct thresholds for the initiation and cessation of aeolian saltation from field measurements. *Journal of Geophysical Research: Earth Surface* 123, 1546–1565. [doi:10.1029/2017JF004416](https://doi.org/10.1029/2017JF004416). Pages of the [preprint](https://arxiv.org/abs/1610.10059), Table 1, p. 5, and pp. 16–17. Return to [the two thresholds](#theory-12.1.1-p9) or [hourly means](#theory-12.1.2-p4).

<a id="carneiro"></a>
[4] M. V. Carneiro, K. R. Rasmussen and H. J. Herrmann (2015). Bursts in discontinuous aeolian saltation. *Scientific Reports* 5, 11109. [doi:10.1038/srep11109](https://doi.org/10.1038/srep11109). P. 6, Figs. 5a and 6. Return to [the wind tunnel](#theory-12.1.1-p12).

<a id="mk17"></a>
[5] Raleigh L. Martin and Jasper F. Kok (2017). Wind-invariant saltation heights imply linear scaling of aeolian saltation flux with shear stress. *Science Advances* 3, e1602569. [doi:10.1126/sciadv.1602569](https://doi.org/10.1126/sciadv.1602569). Eq. 10. Pages of the [preprint](https://arxiv.org/abs/1609.09458), Table 1, p. 3, and pp. 5–7 and 11. Return to [the flux](#theory-12.1.1-p13) or [its constant](#theory-12.1.1-p20).

<a id="stull"></a>
[6] Roland Stull (2017). [*Practical Meteorology: An Algebra-based Survey of Atmospheric Science*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. §18.6.2, p. 707, Eq. 18.25a. Return to [ordinary gusts](#theory-12.1.2-p1).

<a id="oceano"></a>
[7] Raleigh L. Martin, Jasper F. Kok, Chris H. Hugenholtz, Thomas E. Barchyn, Marcelo Chamecki and Jean T. Ellis (2019). High-frequency measurements of aeolian saltation flux: time series data. Dryad, copy at [Zenodo](https://zenodo.org/records/4992068), CC0. [doi:10.5061/dryad.rn8pk0p5n](https://doi.org/10.5061/dryad.rn8pk0p5n). File 30_Minute.zip, site Oceano. The selection, pairs and averages are ours. Accessed 25 December 2026. Return to [the dune](#theory-12.1.2-p9).

<a id="gillette"></a>
[8] D. A. Gillette, T. C. Niemeyer and P. J. Helm (2001). Supply-limited horizontal sand drift at an ephemerally crusted, unvegetated saline playa. *Journal of Geophysical Research* 106(D16), 18,085–18,098. [doi:10.1029/2000JD900324](https://doi.org/10.1029/2000JD900324). P. 18,086. Pp. 18,093–18,097, Tables 4 and 5, Fig. 16. Return to [how crusts form](#theory-12.1.2-p10) or [Owens Lake](#theory-12.1.2-p14).

<a id="fecan"></a>
[9] F. Fécan, B. Marticorena and G. Bergametti (1999). Parametrization of the increase of the aeolian erosion threshold wind friction velocity due to soil moisture for arid and semi-arid areas. *Annales Geophysicae* 17, 149–157. [doi:10.1007/s00585-999-0149-7](https://doi.org/10.1007/s00585-999-0149-7). P. 150, Fig. 1. P. 154, Eq. 14. P. 155, Eq. 15. Return to [damp soil](#theory-12.1.2-p15) or [its law](#theory-12.1.2-p17).

---
theorySection: true
theorySymbols:
  Q: local-impact-charge@theory-24.3.1-p3
  m: local-grain-mass@theory-24.3.1-p3
  v: local-impact-speed@theory-24.3.1-p3
  α: local-ion-yield@theory-24.3.1-p4
  β: local-speed-exponent@theory-24.3.1-p4
  a: local-grain-radius@theory-24.3.1-p5
  ρ: local-material-density@theory-24.3.1-p5
  A: local-effective-area@theory-24.3.1-p7
  N: local-hit-count@theory-24.3.1-p7
  n: local-grain-number-density@theory-24.3.1-p7
  t: local-exposure-time@theory-24.3.1-p7
  π: local-circle-constant@theory-24.3.1-p5
  J: local-residual-current@theory-24.3.2-p25
  q: local-elementary-charge-yield@theory-24.3.2-p5
  z: local-height@theory-24.3.2-p13
  H: local-scale-height@theory-24.3.2-p13
  R: local-moon-radius@theory-24.3.2-p35
  h: local-first-sunlit-height@theory-24.3.2-p35
  δ: local-solar-depression@theory-24.3.2-p21
description: Compare lunar dust impacts with light scattered near the horizon. Find out which grains LADEE could detect and where a shallow layer could escape both searches.
---

# 24.3 LADEE impact measurements and optical limits

<a id="theory-24.3"></a>
<a id="theory-24.3-fig1"></a>
![A spacecraft follows a high arc over the Moon. Its slanting sight line is dashed in shadow and turns solid in sunlight above a thin band of open circles. An enlarged view shows an astronaut's boots among the circles, which represent possible dust.](../../images/ladee-dust/toc.svg)

<a id="theory-24.3-p1"></a>
Could dust drift around an astronaut's boots and escape two searches from orbit? Imagine a layer just 100 meters deep, the open circles in the sketch. We invented these grains for a thought experiment, and the sketch exaggerates the heights. A detector on the curved flight path never touches them. The straight sight line crosses them in shadow and reaches sunlight only at the solid dot. A telescope can look lower than its spacecraft flies and still miss the dust. How high would the layer have to reach before sunlight fell on any grains along that line?

<a id="theory-24.3-p2"></a>
There was a reason to look. Images taken during the Apollo missions had been modeled as a tall cloud of fine dust. [One early model](#theory-24.3.2-p13) put 60,000 grains in each cubic meter at the ground and still tens of thousands at a height of 3 km. A spacecraft passing through such a cloud should notice it.

<a id="theory-24.3-p5"></a>
NASA's Lunar Atmosphere and Dust Environment Explorer (LADEE) searched in two ways. One instrument caught grains that hit the spacecraft. The other looked for sunlight scattered by grains along a line of sight. The impact detector also added up charge from hits too small to stand out one by one. Charge collected per second is an electric *current*. For one second in every ten, a voltage change shut out the charge from impacts. Whatever still registered served as the background. Subtract it, and the current left over can come from dust or from slow *ions*, charged particles in the surrounding gas that the voltage change also shuts out.

<a id="theory-24.3-p6"></a>
That leftover current can set a limit. Suppose the background holds steady and slow ions can only add to the current. Choose one grain size, one impact speed and the charge such a hit releases. Now give all the leftover current to dust. The result is the largest average number of those grains per cubic meter during the seconds when the detector could sense dust. It describes the whole track only if those seconds sample the dust fairly. Choose a different size and the limit changes.

## Knowledge graph

<a id="theory-24.3-fig2"></a>
<img src="../../images/ladee-dust/map.svg" width="340" alt="Grain radius affects three signals. An archive selection of single hits, for grains above 0.3 micrometers in radius, gives 0.86 per 1,000 cubic meters at 25 km and lunar midnight. Dust and ions both supply the net current, in an unknown split. A telescope looked for sunlight scattered by dust and saw no dust trend. The current sets a ceiling. For a typical five-minute sunrise crossing near 3 km in the solar wind, the track average is limited to about 100 grains of radius 0.1 micrometer per cubic meter. That rules out 1,000 per cubic meter for all five minutes, if the grains are nearly still, release the assumed charge and are sampled fairly along the track. A shallow layer is still open. In a sketch of the Moon, the layer lies below the flight path and is dark on the sight line, which turns sunlit farther on. The layer is imagined.">

<a id="theory-24.3-p3"></a>
Start at the top, where grain radius shapes three signals. For single hits, the map quotes an archive table that selects grains above 0.3 µm. Its mission average is [0.86 grains per thousand cubic meters](#theory-24.3.1-p15) at 25 km and lunar midnight. Smaller grains add their charge to the leftover current, where ions join them. Sunlit grains can scatter light toward a telescope from far away.

<a id="theory-24.3-p7"></a>
Follow the current down to the verdict. For a sunrise crossing about 3 km up in the solar wind, the stream of charged particles from the Sun, the [typical limit](#theory-24.3.2-p6) is about 100 grains of radius 0.1 µm per cubic meter. Now picture 1,000 per cubic meter for all five minutes. If the grains are nearly still and release as much charge as the laboratory grains did, the leftover current is too small for this cloud. A short dense patch could still pass, because the limit is an average. The midnight count cannot settle the matter. It describes larger grains at another place and time.

<a id="theory-24.3-p4"></a>
Now look at the Moon, where the sketch combines the two searches. The flight path passes above the shallow layer. The sight line crosses it, but only where the line is dashed and dark. For one line that we [work out later](#theory-24.3.2-p21), sunlight arrives about 600 meters up. To see where the limits come from, start with a single impact.

<a id="theory-24.3.1"></a>
## 24.3.1 Impact ionization and effective area

### Which charge weighs the grain?

<a id="theory-24.3.1-p1"></a>
A dust grain about 0.4 µm in radius meets a spacecraft at more than a kilometer per second. How could you weigh it? The Lunar Dust Experiment, LDEX, used the electrical signal from the collision. A fast impact makes a small puff of electrons and ions at the metal target. An electric field pulls the two apart, and LDEX measures each as an electrical pulse [[1]](#instrument "Horányi et al. (2014) · p. 97, Eq. 1 and text · Impact plasma, charge separation and collection.").

<a id="theory-24.3.1-p2"></a>
The grain may also arrive with a charge of its own. A positively charged grain draws negative charge onto the target as it approaches. If the signal is strong enough, we see a dip before the impact. This early dip is the *image charge*. The pulse that follows is the *impact charge*, made when the grain strikes [[2]](#sis "LDEX Software Interface Specification, Rev E (2015) · p. 14 and Fig. 2, p. 13 · Image-charge dip before impact, then plasma collection.").

<a id="theory-24.3.1-p19"></a>
Use the impact charge to estimate mass. The image signal tells us about the charge the grain carried. In one laboratory shot, a grain of $1.01\times10^{-15}$ kg moving at 1.83 km/s carried 0.94 fC, where 1 fC is $10^{-15}$ coulombs [[1]](#instrument "Horányi et al. (2014) · p. 103, Fig. 9 · Mass, speed and carried charge of one accelerator grain."). The calibration below predicts about 1.8 fC of impact charge for the same grain. But a missing dip alone cannot establish that a grain was neutral.

### The same pulse at two speeds

<a id="theory-24.3.1-p3"></a>
The [Apollo detector](apollo-surface-dust-observations.md#theory-24.2.2-p1) left us asking whether a grain made a pulse. Here we ask what an impact pulse can tell us about the grain. A heavier grain makes more charge. So does a faster one, and speed matters far more. The LDEX team fired olivine grains at an engineering model of the instrument and fitted the charge $Q$ carried by the positive ions. Measure speed relative to the detector here. The [speed at the start of free flight](regolith-and-ballistic-motion.md#theory-24.1.2-p2) is a different quantity. For a grain of mass $m$ striking at speed $v$, the fit is

<a id="theory-24.3.1-eq1"></a>
[Equation 24.3.1.1](#theory-24.3.1-eq1)

$$
\begin{gathered}
Q=\alpha\,m\left(\frac{v}{1\ \text{km s}^{-1}}\right)^{\beta},\\
\alpha=0.103\ \text{C kg}^{-1},\quad \beta=4.76.
\end{gathered}
$$

<a id="theory-24.3.1-p4"></a>
Here $\alpha$ is the charge per kilogram at 1 km/s and $\beta$ sets how steeply the charge climbs with speed [[2]](#sis "LDEX Software Interface Specification, Rev E (2015) · pp. 11, 14–15, characteristic speed, engineering model and ion fit · Coefficient 0.103 ± 0.001 and exponent 4.76 ± 0.15."). One pulse cannot give both $m$ and $v$. LDEX masses use a speed worked out from the spacecraft's orbit, so each mass is *conditional* on that speed.

<a id="theory-24.3.1-p20"></a>
Suppose LDEX records 1 fC. For this example take 1.65 km/s, close to the nominal 1.67 km/s. A grain already moving 0.3 km/s in the same direction as the spacecraft would strike at only 1.35 km/s.

| Impact speed | Yield, $Q/m$ | Mass for 1 fC | Radius |
| ---: | ---: | ---: | ---: |
| 1.65 km/s | 1.12 C/kg | $9.0\times10^{-16}$ kg | 0.40 µm |
| 1.35 km/s | 0.43 C/kg | $2.3\times10^{-15}$ kg | 0.55 µm |

<a id="theory-24.3.1-p5"></a>
The pulse is the same, but the slower grain must be 2.6 times heavier. Its radius $a$ is 1.37 times as large, because the mass of a solid sphere, $m=\tfrac43\pi a^3\rho$ with $\pi\approx3.142$, grows with the cube of radius. The table takes $\rho$, the density of the grain material, to be 3,320 kg/m³ for olivine. Even at a known speed, the laboratory masses carried an error factor of 1.6 [[1]](#instrument "Horányi et al. (2014) · pp. 106–107, §4.9, Eq. 2 and Fig. 12 · Platinum-coated olivine, its density and the 1.6 error factor."). The test grains were also coated with platinum, and we found no published correction for lunar dust.

### How much space did the detector sweep?

<a id="theory-24.3.1-p6"></a>
Imagine a tube as wide as the detector opening, stretching along the spacecraft's path. How many grains would it hold?

<a id="theory-24.3.1-p7"></a>
Let $A$ be the *effective area*, the part of the opening that can turn an arriving grain into a recorded hit. For a single arrival direction and relative speed $v$, the volume sampled is $Avt$, where $t$ is the active time, when the detector can register a hit. Use meters per second here, even though the calibration takes kilometers per second. Let $n$ be the true number density of the grains the detector can count, spread evenly. If it records $N$ hits, our estimate of that density, written with a hat, is

<a id="theory-24.3.1-eq2"></a>
[Equation 24.3.1.2](#theory-24.3.1-eq2)

$$
\hat n=\frac{N}{A\,v\,t}.
$$

<a id="theory-24.3.1-p8"></a>
Try it with published values. Over the mission, LDEX averaged 1.25 hits per minute from grains that made at least 0.3 fC. Its stated sensitive area was 0.01 m² and its orbital speed was 1.6 km/s, or 1,600 m/s [[3]](#cloud "Horányi et al. (2015) · p. 324 and Fig. 1 for speed and hit rate, Methods for area · Inputs to the swept volume."). At that average rate, one active hour gives 75 hits. The tube is 5,760 km long and holds 57,600 m³, so $\hat n=1.3\times10^{-3}$ m⁻³. That is one counted grain in about 770 m³. Random counting alone gives an uncertainty of about $1/\sqrt{75}$, or 12%.

<a id="theory-24.3.1-p9"></a>
Before you reuse an area, ask what it already includes. Grains must pass three wire grids, which together let about 73% through when they arrive straight on [[1]](#instrument "Horányi et al. (2014) · p. 99, §4.2 · Three 90% open screens. Their product is 72.9%, printed as 72%. The interface specification, p. 13, gives about 67%."). The paper that gives 0.01 m² does not say whether that area includes grid losses. The current analysis below uses 0.0076 m² with the grids included [[4]](#terminator "Szalay and Horányi (2015) · PDF pp. 4–5 · Sensitive area at normal incidence including grid transmission."). Applying the grid loss to that smaller area again would count it twice.

<a id="theory-24.3.1-p21"></a>
Direction matters too. The area shrinks for grains arriving at an angle and reaches zero at 68° from straight on [[3]](#cloud "Horányi et al. (2015) · Methods, The LDEX instrument · Area falls to zero outside the 68° dust field of view."). LDEX normally pointed within 5° of its direction of travel [[1]](#instrument "Horányi et al. (2014) · p. 97 · Pointing within ±5° of the ram direction."), which kept slow-moving dust near the center of its view.

### Change the speed

<a id="theory-24.3.1-p10"></a>
Keep the 75 hits in one hour. Suppose you assumed 1.65 km/s and the grains actually struck at 1.35 km/s. Before reading on, predict what happens to the mass and to the density.

<a id="theory-24.3.1-p11"></a>
Both were too low. Each grain is 2.6 times heavier than you reported. The tube is also shorter, so the density of the counted grains is $1.65/1.35=1.22$ times higher.

<a id="theory-24.3.1-p22"></a>
A third effect hides in the counting rule. At 1.65 km/s, a cut at 0.3 fC accepts grains above about 0.27 µm. At 1.35 km/s, it accepts only those above 0.37 µm. Under this idealized cut the slower grains between those sizes can hit the target without entering your count. Real yields scatter around the fit. A count belongs to a charge cut, and the speed turns that cut into a size.

<details class="theory-proof">
<summary>Show full derivation · Equations 24.3.1.3 and 24.3.1.4, from hits to density and from charge to size</summary>

<a id="theory-24.3.1-p12"></a>
In a short time $dt$, the grains that reach the detector fill a volume $A(t)\,v(t)\,dt$. Here $A(t)$ already allows for the arrival angle, so no extra cosine is needed. Let $n$ describe one fixed selection of grains, such as sizes that pass the charge cut at every speed along the path. If that $n$ stays constant, it comes out of the sum over time. If the cut admits different sizes as the speed changes, $n$ changes too and must stay inside the integral.

<a id="theory-24.3.1-p23"></a>
The integral predicts the mean count $\bar N$ over many repeated flights. We have one flight, so we put its observed count $N$ in place of the mean and call the result the estimate $\hat n$. Equation 24.3.1.2 follows when $A$ and $v$ are also constant [[2]](#sis "LDEX Software Interface Specification, Rev E (2015) · §3.2, pp. 19–20 · Density from counts divided by integrated area and speed.").

<a id="theory-24.3.1-eq3" tabindex="-1"></a>
[Equation 24.3.1.3](#theory-24.3.1-eq3) · Counts divided by exposure

$$
\begin{aligned}
\bar N&=\int n\,A(t)\,v(t)\,dt
=n\int A(t)\,v(t)\,dt,\\
\hat n&=\frac{N}{\int A(t)\,v(t)\,dt}.
\end{aligned}
$$

<a id="theory-24.3.1-p13"></a>
The units are hits divided by m² × m/s × s, which leaves hits per m³. For the size cut, put the sphere's mass, $m=\tfrac43\pi a^3\rho$, into [Equation 24.3.1.1](#theory-24.3.1-eq1). Let $Q_{\min}$ be the smallest charge accepted and $a_{\min}$ the matching radius.

<a id="theory-24.3.1-eq4" tabindex="-1"></a>
[Equation 24.3.1.4](#theory-24.3.1-eq4) · A charge cut becomes a size cut

$$
a_{\min}=\left[\frac{3Q_{\min}}{4\pi\rho\,\alpha}\right]^{1/3}
\left(\frac{v}{1\ \text{km s}^{-1}}\right)^{-\beta/3}.
$$

<a id="theory-24.3.1-p14"></a>
For $Q_{\min}=0.3$ fC and $\rho=3{,}320$ kg/m³, this gives 0.268 µm at 1.65 km/s and 0.369 µm at 1.35 km/s. Their ratio is $(1.65/1.35)^{4.76/3}=1.37$, the radius ratio in the table.

</details>

### Check a delivered density

<a id="theory-24.3.1-p15"></a>
The swept-volume equation, [Equation 24.3.1.2](#theory-24.3.1-eq2), can catch a mistake in someone else's table. NASA's archive holds LDEX [densities averaged over the mission](https://sbnarchive.psi.edu/pds4/ldex/ladee_ldex_20240411/data_derived/ldex_ltden_pds_derived.tab). They describe grains above 0.3 µm in *radius*, while our count used a cut of 0.3 fC in *charge*. The radius is the table's selection, not a promise that LDEX detects every larger grain. At 1.35 km/s, our ideal charge cut would miss a grain of 0.32 µm. Split each row at its spaces. The first entry is the altitude in kilometers and the second is the density at midnight. Check that the exponent has two digits before converting. The row for `25.00` reads `8.63E-04`, or $8.63\times10^{-4}$ m⁻³. That is the map's 0.86 grains per thousand cubic meters [[5]](#density "LDEX density product, release 2024-04-11 · Label fields ALTITUDE and DENSITY_0000_LT, data row 25.00 km · Midnight density for grains above 0.3 µm in radius.").

<a id="theory-24.3.1-p24"></a>
Why not follow the file's label, which tells software where each column sits? It starts this field one character too early, so the field ends before the last digit. A program that obeys the label reads `8.63E-0`, or 8.63 m⁻³, which is 10,000 times too high [[5]](#density "LDEX density product, release 2024-04-11 · Label fields DENSITY_0000_LT and ERROR_0000_LT, data row 25.00 km · Nine-byte field that ends before the last exponent digit.").

<a id="theory-24.3.1-p16"></a>
Turn the swept-volume equation around to get the expected hit rate, $nAv$. With 0.01 m² and 1,600 m/s, 8.63 m⁻³ would mean about 140 hits every second. The intact value gives 0.8 per minute, close to the 1.25 LDEX averaged. Those two rates come from different selections and sampling times, so the match checks only the scale.

<a id="theory-24.3.1-p17"></a>
What does the intact value describe? It is a mission average for counted grains at 25 km and midnight. It says nothing about smaller grains or dust near the ground. The archive omits noon to 18:00 local time to keep sunlight out of the instrument. The table treats density as steady over the mission. It also treats each grain as caught at the top of a vertical path, so that the impact speed equals the spacecraft's speed. The printed uncertainty, $9.42\times10^{-5}$ m⁻³, covers counting alone [[2]](#sis "LDEX Software Interface Specification, Rev E (2015) · pp. 19–20 · Steady density, turning-point assumption and counting error.").

<a id="theory-24.3.1-p18"></a>
Now shrink the grain to 0.1 µm. Count its charge in *elementary charges*, the charge on one proton, about $1.602\times10^{-19}$ coulombs. In that unit the 0.3 fC cut is nearly 1,900. At 1.6 km/s our olivine fit gives the small grain just 84, and the LDEX team quotes a round 100 [[3]](#cloud "Horányi et al. (2015) · Methods, The LDEX instrument · Expected charge from a 0.1 µm grain at 1.6 km/s."). Such a grain goes uncounted, yet its charge still reaches the ion detector. If thousands arrived, could their charges add up to a current we could measure?

<a id="theory-24.3.2"></a>
## 24.3.2 Plasma background, altitude and optical sensitivity

### Add up the charge

<a id="theory-24.3.2-p1"></a>
They could. LDEX summed the ion signal over a tenth of a second at a time [[4]](#terminator "Szalay and Horányi (2015) · PDF p. 2 · Impact charge at 0.1 µm, threshold for single impacts and summed current."). The study of this current puts the threshold for detecting an individual impact at roughly 3,000 elementary charges. The 0.3 fC cut in our counting example, nearly 1,900, comes from a different analysis. A 0.1 µm grain falls far below both.

<a id="theory-24.3.2-p2"></a>
The archive gives the signal, the background and their difference in elementary charges per second, written e/s [[6]](#current "LDEX archive, release of 11 April 2024 · data label for 2013 days 297–304 · Unit of the current fields."). These are totals for the whole detector, not rates per unit area. Near the sunrise terminator, the line where night gives way to day, the typical five-minute average of the difference was about $10^5$ e/s [[4]](#terminator "Szalay and Horányi (2015) · PDF p. 4, Table 2 · Typical residual current at the terminator."). That is $1.6\times10^{-14}$ A. But a current carries no label saying which charges came from dust. What else could supply them?

### What else makes current?

<a id="theory-24.3.2-p3"></a>
Sunlight, the solar wind and the Moon's thin atmosphere can. To remove part of this background, LDEX changed a voltage inside the detector. For nine seconds of every ten it drew in nearly all positive ions, including those made by dust impacts. For the tenth second it turned away ions with less than about 30 electronvolts of energy. Impact ions carry about 1 electronvolt, so the detector went blind to dust while fast ions and electrons released by ultraviolet light kept registering [[4]](#terminator "Szalay and Horányi (2015) · PDF p. 2, Table 1 · The two voltage settings and what each one collects.").

<a id="theory-24.3.2-p25"></a>
If you start with accumulated charges, divide each by its own exposure time. Subtract the second average rate from the first. The remainder is the residual current $J$, in e/s,

<a id="theory-24.3.2-eq1"></a>
[Equation 24.3.2.1](#theory-24.3.2-eq1)

$$
J=J_{\text{dust}}+J_{\text{slow ions}}.
$$

<a id="theory-24.3.2-p4"></a>
The voltage change removes slow ions along with the dust signal, so the subtraction cannot tell the two apart. We need two assumptions to go further. The slow ions add a positive current, and the rest of the background holds steady during the switch. Then the dust current can be no larger than $J$. A positive residual gives a ceiling on dust. It does not show that any dust arrived. If all of it did come from 0.1 µm grains, how many would there be?

### From leftover current to a ceiling

<a id="theory-24.3.2-p5"></a>
The swept tube from Section 24.3.1 turns this current into a density, but $n$ changes meaning. There, it counted every grain above a cut. Here let $n$ be the number per cubic meter of grains that all share one chosen size, averaged over the active seconds, when the detector could sense dust. Let $q$ be the impact charge of one grain counted in elementary charges, so $q=Q/(1.602\times10^{-19}\ \text{C})$. The current study also takes its own inputs, including a characteristic speed of 1.7 km/s [[4]](#terminator "Szalay and Horányi (2015) · PDF pp. 2, 4–5 · Yield coefficient, characteristic speed, grain density and sensitive area.").

| Input | Hits, §24.3.1 | Current, here |
| --- | ---: | ---: |
| Elementary charges per kilogram at 1 km/s | $6.43\times10^{17}$ | $6.24\times10^{17}$ |
| Density of grain material | 3,320 kg/m³ | 3,000 kg/m³ |
| Effective area | 0.01 m² | 0.0076 m² |
| Charges from a 0.1 µm grain at 1.6 km/s | 84 | 73 |

<a id="theory-24.3.2-p26"></a>
The last row shows the same grain at the same speed under two sets of inputs. The lower material density makes the sphere lighter and takes off about 10%. The yield takes off another 3%, because this study uses 0.10 C/kg where the earlier fit had 0.103. From here on we use the right-hand column.

<a id="theory-24.3.2-p27"></a>
The detector sweeps a volume $Av$ each active second, with $A$ in m² and $v$ in m/s. So $nAv$ grains arrive and supply $nAvq$ charges per second. The ceiling is

<a id="theory-24.3.2-eq2"></a>
[Equation 24.3.2.2](#theory-24.3.2-eq2)

$$
n\le\frac{J}{A\,v\,q}.
$$

<a id="theory-24.3.2-p28"></a>
Try a radius of 0.1 µm. Each sphere has a mass of $1.26\times10^{-17}$ kg. Use the study's characteristic 1.7 km/s, a little faster than the 1.6 km/s in the table, so the charge will exceed 73. The yield takes speed in kilometers per second, so $q=(6.24\times10^{17})(1.26\times10^{-17})(1.7)^{4.76}\approx98$. The swept volume takes meters per second, so $Av=7.6\times10^{-3}\times1{,}700=12.9$ m³/s. With $J=10^5$ e/s, the ceiling is $n\le10^5/(12.9\times98)\approx79$ m⁻³.

<a id="theory-24.3.2-p6"></a>
The authors report a typical limit of about 100 m⁻³ at 3 km in the solar wind [[4]](#terminator "Szalay and Horányi (2015) · PDF pp. 4–5, Figs. 3–4 · Averaging window, speed for each crossing and limit in the solar wind."). Our 79 is an illustration. It uses one typical current and one speed, and we assign it to no particular crossing or height. Their round figure summarizes many crossings. Each one averages the residual over five minutes around sunrise and uses the spacecraft's speed at the time, which treats the grains as nearly still. We quote their 100 when we compare instruments and keep 79 to check the arithmetic.

<a id="theory-24.3.2-p29"></a>
Some crossings came while the Moon was inside Earth's magnetic tail, the *geotail*, and sheltered from the solar wind. For those the authors report about 40 m⁻³, with no altitude given [[4]](#terminator "Szalay and Horányi (2015) · PDF p. 5, Fig. 4 · Limit in the geotail and scatter among crossings."). Neither number comes with a confidence level, and individual crossings vary widely around both.

<details class="theory-proof">
<summary>Show full derivation · Equation 24.3.2.3, from two voltage settings to a number ceiling</summary>

<a id="theory-24.3.2-p7"></a>
Write $J_{\text{nominal}}$ for the current in the first nine seconds and $J_{\text{switched}}$ for the current in the tenth. Photoelectrons supply $J_{\text{photo}}$ and fast ions supply $J_{\text{fast ions}}$ in both. Assume that neither changes between the two settings and that $J_{\text{slow ions}}\ge0$.

<a id="theory-24.3.2-eq3" tabindex="-1"></a>
[Equation 24.3.2.3](#theory-24.3.2-eq3) · The shared background cancels

$$
\begin{aligned}
J_{\text{nominal}}&=J_{\text{dust}}+J_{\text{slow ions}}\\
&\quad+J_{\text{photo}}+J_{\text{fast ions}},\\
J_{\text{switched}}&=J_{\text{photo}}+J_{\text{fast ions}},\\
J&=J_{\text{nominal}}-J_{\text{switched}}\\
&=J_{\text{dust}}+J_{\text{slow ions}}\ge J_{\text{dust}},\\
J_{\text{dust}}&=nAvq\quad\Rightarrow\quad n\le\frac{J}{Avq}.
\end{aligned}
$$

<a id="theory-24.3.2-p8"></a>
The units check. Charges per second divided by m² × m/s × charges per grain leave grains per cubic meter. The last line assumes one grain size, one impact speed and arrival straight into the detector. Its $n$ is the average over the nominal seconds, the only ones that sense dust. If the background shifts within the ten-second cycle, the subtraction can err in either direction.

</details>

<a id="theory-24.3.2-p9"></a>
Why might the true density be lower? The current showed no trend with altitude, and it tended to follow the density of the solar wind. The authors concluded that slow ions probably supplied much of it [[4]](#terminator "Szalay and Horányi (2015) · PDF p. 5 · Solar wind correlation, lack of altitude trend and the inferred ion contribution."). The difference between the solar wind and geotail limits does not measure the ion share, because the Moon's electrical surroundings also change inside the geotail.

<a id="theory-24.3.2-p30"></a>
The calibration could push the other way. It used olivine test grains [[2]](#sis "LDEX interface specification, Rev E · PDF p. 14 · Olivine test grains."). If lunar grains free less charge, the ceiling rises.

### Double the radius

<a id="theory-24.3.2-p10"></a>
Keep the current, speed, area and grain density fixed, but let every grain have a radius of 0.2 µm. Will the ceiling rise or fall? Decide before reading on. Doubling the radius multiplies the mass by eight. At fixed speed the charge grows in proportion to mass, so $q$ becomes 784 and the ceiling falls to $79/8\approx9.9$ m⁻³. The upper limit on dust mass per cubic meter stays at $9.9\times10^{-16}$ kg/m³ in both cases.

**At a known speed, the current limits the mass of dust per cubic meter. To turn that into a number of grains, we have to choose a size.**

<a id="theory-24.3.2-p11"></a>
Speed affects both the volume swept and the charge per grain, so the ceiling varies as $v^{-(1+\beta)}$. For the original 0.1 µm grains, slowing from 1.7 to 1.6 km/s cuts $q$ from 98 to 73 and raises our ceiling from 79 to 112 m⁻³. Now let the grains drift along with the spacecraft at 0.3 km/s, so they strike at 1.4 km/s. The ceiling reaches about 240 m⁻³. A cloud of 200 per cubic meter would then fit the current. The map's 1,000 still would not.

<a id="theory-24.3.2-p31"></a>
Size has boundaries at both ends. Halving the radius to 0.05 µm gives a grain of $1.6\times10^{-18}$ kg, below the smallest mass in the stated calibration range, $5\times10^{-18}$ kg [[2]](#sis "LDEX interface specification, Rev E · PDF p. 14 · Calibrated mass range."). At about 0.31 µm and 1.7 km/s, one grain makes roughly 3,000 charges and could be detected on its own.

### What can a five-minute average hide?

<a id="theory-24.3.2-p12"></a>
At 1.7 km/s, five minutes covers 510 km of track. Suppose the map's cloud of 1,000 grains per cubic meter fills only 5% of that track, about 26 km, with no dust elsewhere. Its average along the track is just 50, which fits under the typical 100.

<a id="theory-24.3.2-p32"></a>
The current gives that same average only if the active seconds sample the patch fairly. LDEX could sense dust for nine seconds of every ten, or 270 seconds in five minutes. The spacecraft crosses the patch in 15 seconds, and between 13 and 14 of them are active, depending on when the voltage switches. At constant speed and response the inferred average lies between 48 and 52. A burst lasting one second could fall entirely in the switched second and leave no dust signal at all.

### How low did the spacecraft fly?

<a id="theory-24.3.2-p33"></a>
Different sunrise crossings passed the terminator at heights from about 3 to 250 km [[4]](#terminator "Szalay and Horányi (2015) · PDF pp. 4–5 · Fig. 3, five-minute averaging window and range of crossing altitudes, including the April low passes."). Only crossings in April 2014 dipped below 10 km. To extend one crossing average down to the ground, we must assign it a height, assume it represents the region and specify how density changes with height. A common choice is an exponential profile,

<a id="theory-24.3.2-eq4"></a>
[Equation 24.3.2.4](#theory-24.3.2-eq4)

$$
n(z)=n_0\,e^{-z/H},
$$

<a id="theory-24.3.2-p13"></a>
where $z$ is altitude, $n_0$ is the density at the surface and $H$ is the scale height, the climb over which density falls to 37% of its value. Treat the five-minute average as the density at 3 km and hold it to the published 100 m⁻³. Then test the tall cloud from the opening. The LDEX study compares that early model with its current at a radius of 0.1 µm, the size behind our limit. Its table lists $H=9.3$ km and 60,000 m⁻³ at the surface [[4]](#terminator "Szalay and Horányi (2015) · PDF p. 4, Table 2 · Comparison at a radius of 0.1 µm, with the surface density and scale height of the McCoy (1976) model."). That implies about 43,000 m⁻³ at 3 km. With the same scale height, the current allows at most about 140 m⁻³ at the ground. Under these assumptions the widespread cloud is ruled out.

<a id="theory-24.3.2-p34"></a>
Now make the layer shallow. With $H=0.5$ km, the surface could hold 40,000 m⁻³ and still meet the same limit at 3 km. This case is also sensitive to the height we assigned. If the detector spent half its active time at 3 km and half at 4 km, with constant response, the same average would allow 176 m⁻³ at 3 km. The flight says much about the tall cloud and little about the shallow layer.

### A line of sight reaches lower

<a id="theory-24.3.2-p14"></a>
LADEE carried another instrument that could look below its own orbit. In April 2014 the Ultraviolet and Visible Spectrometer, UVS, stared from about 20 km up at a point in the sky 12° from the Sun [[7]](#optical "Sharma et al. (2021) · manuscript pp. 3, 6 · Altitude, viewing geometry and expected trend."). As the spacecraft moved, its line of sight sank toward the Moon's edge. For an extended layer, the predicted brightness depends on how much light each grain scatters toward the telescope and how many grains lie along the sunlit part of the view. The model brightened as the view sank.

<a id="theory-24.3.2-p36"></a>
The raw signal fluctuated even over dark ground, which the authors attributed to the instrument. After spectral filtering, the five observations used for the limits showed no clear rise [[7]](#optical "Sharma et al. (2021) · manuscript pp. 3, 6, 10, 15–16 · Raw fluctuations, filtering and the five observations used.").

<a id="theory-24.3.2-p15"></a>
How much dust could have gone unnoticed? The answer depends on grain size, because a 0.1 µm grain scatters little of this light. It also depends on the assumed profile. For 0.1 µm grains with $H=1$ km, the authors' text gives a 95% upper limit of 31,000 m⁻³ at the surface [[7]](#optical "Sharma et al. (2021) · manuscript p. 16 · Limit for a single grain size of 0.1 µm and a 1 km scale height."). Equation 24.3.2.4 carries that limit, $n_{\max}$, up to 3 km,

<a id="theory-24.3.2-eq5"></a>
[Equation 24.3.2.5](#theory-24.3.2-eq5)

$$
n_{\max}(3\ \text{km})=31{,}000\,e^{-3}\approx1{,}543\ \text{m}^{-3}.
$$

<a id="theory-24.3.2-p16"></a>
The authors round this to 1,500 [[7]](#optical "Sharma et al. (2021) · manuscript p. 17 · Limit at 3 km and comparison with LDEX."). Their manuscript's figures disagree with its text. We read about 90,000 m⁻³ at the surface from Fig. 9 and, separately, roughly 4,000 at 3 km from the line in Fig. 10 [[7]](#optical "Sharma et al. (2021) · manuscript pp. 17–18, Figs. 9–10 · Plotted limits, read from the axes by us."). Carrying 90,000 up through the same profile gives about 4,500, so the two rough readings agree better with each other than with the text. We cannot tell which is right, so we keep both.

<a id="theory-24.3.2-p17"></a>
The code below repeats the LDEX calculation for two radii and carries the UVS text limit up to 3 km. Check that it returns 79.0 and 9.9 m⁻³, then 1,543 m⁻³. Read each LDEX result as a track average only if the active, dust-sensitive seconds sample the track fairly. The last line only prints our reading of Fig. 10.

```python
"""Turn a leftover LDEX current into a ceiling on grain number."""

from math import exp, pi

leftover_current = 1.0e5  # elementary charges per second
sensitive_area = 7.6e-3  # m2, at normal incidence
impact_speed = 1.7  # km/s
grain_density = 3000.0  # kg/m3

print(f"LDEX sunrise example at {impact_speed} km/s")
print("Assign all residual current to dust.")
print("Assume sensitive intervals represent the whole track.")
for radius_um in (0.1, 0.2):
    grain_mass = 4 / 3 * pi * (radius_um * 1e-6) ** 3 * grain_density  # kg
    charge_per_grain = 6.24e17 * grain_mass * impact_speed**4.76
    swept_volume_rate = sensitive_area * impact_speed * 1000  # m3/s
    number_ceiling = leftover_current / (swept_volume_rate * charge_per_grain)
    print(
        f"LDEX {radius_um} µm: {charge_per_grain:.0f} charges per grain, "
        f"5-min track mean ≤ {number_ceiling:.1f} grains/m³"
    )

# UVS: 0.1 µm only, with the assumed 1 km scale height
uvs_ceiling = 31_000 * exp(-3 / 1)
print(f"UVS text model, 0.1 µm at 3 km: {uvs_ceiling:.0f} grains/m³ upper limit")
print("Our reading of UVS Fig. 10 at 3 km is about 4,000 grains/m³.")
```

```text
LDEX sunrise example at 1.7 km/s
Assign all residual current to dust.
Assume sensitive intervals represent the whole track.
LDEX 0.1 µm: 98 charges per grain, 5-min track mean ≤ 79.0 grains/m³
LDEX 0.2 µm: 784 charges per grain, 5-min track mean ≤ 9.9 grains/m³
UVS text model, 0.1 µm at 3 km: 1543 grains/m³ upper limit
Our reading of UVS Fig. 10 at 3 km is about 4,000 grains/m³.
```

<a id="theory-24.3.2-p37"></a>
Now change only `impact_speed` to 1.6. The LDEX ceilings should become 112.0 and 14.0 m⁻³, while the UVS line stays put. If you start from the printed, rounded 73, you will get 113.

<a id="theory-24.3.2-p18"></a>
Which instrument allows fewer grains at 3 km? Compare the three marks at that height. The LDEX square shows the published 100.

<a id="theory-24.3.2-fig1"></a>
<img src="../../images/ladee-dust/limits.svg" width="340" alt="Upper limits for grains of radius 0.1 µm, with height from 0 to 5 km against density on a logarithmic scale. At 3 km, a square marks the LDEX solar wind limit of 100 grains per cubic meter. A filled circle labeled UVS text, 1,500 sits on a dashed line, the UVS limit for an assumed profile, which slopes from 31,000 at the surface to about 210 at 5 km. An open diamond labeled UVS figures, about 4,000 sits to the right of the line. Arrows on all three marks point toward lower densities.">

[**Figure 24.3.2.1.**](#theory-24.3.2-fig1) Arrows point toward densities still allowed. One step between labeled ticks multiplies the density by ten. The square is the published typical limit for five-minute sunrise averages in the solar wind. The dashed line is the limit in the optical paper's text, carried through its assumed 1 km scale height. Its value at the ground comes from that profile, not from a reading there. The circle sits on the line at 1,543 m⁻³, labeled with the paper's 1,500. The open diamond is our approximate reading of the manuscript's Fig. 10 and does not belong to the line.

<a id="theory-24.3.2-p19"></a>
LDEX does, whichever UVS value is right. Give LDEX the same 1 km scale height and its 100 at 3 km becomes about 2,000 at the ground, against 31,000 for UVS. The 40,000 we found earlier belonged to a shallower profile. Still, the studies describe uncertainty differently. UVS states 95%, but only for the chosen size, scale height and light-scattering model. LDEX gives an order of magnitude that assumes every leftover charge came from dust. Both instruments looked near sunrise, but we have no pair of readings matched in place and time.

### What stayed in the dark?

<a id="theory-24.3.2-p20"></a>
UVS reaches below the spacecraft, but only where dust is in sunlight. As the line of sight neared the ground just beyond the terminator, part of it lay in the Moon's shadow. The authors' calculation counts dust only where the line is lit [[7]](#optical "Sharma et al. (2021) · manuscript p. 5, Fig. 1, and p. 13, Eq. 9 · Shadowed part of the line of sight and start of the sunlit path."). Where that lit part begins changes with each view, so no single altitude separates what UVS tested from what it did not. A [lidar can also miss nearby dust](../measurements/elastic-lidar.md#theory-10.27.1-p14). There the laser beam and the receiver’s view barely overlap. Here the missing ingredient is sunlight.

<a id="theory-24.3.2-p38"></a>
The authors describe the observations as probing about 1 to 10 km and extend their limits below 1 km [[7]](#optical "Sharma et al. (2021) · manuscript pp. 3, 17 · Altitudes probed and the claim below 1 km."). For dust in shadow, we read that extension as a consequence of the assumed profile.

<a id="theory-24.3.2-p21"></a>
Now return to the invented layer, 100 m deep with a sharp top. LDEX, passing 3 km above the ground, collects none of it. On the sight line, grains add light only beyond the point where the line enters sunlight. How high is that point? In our own example, the Moon is a smooth sphere and the Sun is a point. The sight line just grazes the surface and heads straight toward the sunrise. At the grazing point the Sun is still an angle $\delta=3°$ below the horizon. This is not the 12° between the UVS view and the Sun.

<a id="theory-24.3.2-p35"></a>
Sketch a slice through the Moon that holds its center C, the sight line and the Sun. The sight line touches the ground at S. A little farther toward the Sun, the first unblocked solar ray touches the ground at T. The two lines cross at P, the first sunlit point on the sight line, a height $h$ above the ground. Join S, T and P to the center. The two lines differ in direction by $\delta$, and each meets its radius at a right angle, so the radii CS and CT are also $\delta$ apart. That makes two right triangles. Each has the Moon's radius $R$ as one side, and they share the longest side, CP, of length $R+h$. The triangles therefore match, and each takes half of $\delta$ at the center. So $\cos(\delta/2)=R/(R+h)$, which gives

<a id="theory-24.3.2-eq6"></a>
[Equation 24.3.2.6](#theory-24.3.2-eq6)

$$
h=R\left[\frac{1}{\cos(\delta/2)}-1\right].
$$

<a id="theory-24.3.2-p39"></a>
With $R=1{,}737$ km and $\delta=3°$, the first sunlit point is about 600 m up. The 100 m layer stays dark along this line. A layer 700 m deep would put some sunlit grains on it. Before reading on, move the Sun to 1° below the horizon. Does the 100 m layer still hide?

<a id="theory-24.3.2-p40"></a>
It does not. The first sunlit point drops to 66 m, and grains near the top of the same layer now catch the light. Whether UVS would notice depends on how much they scatter.

<a id="theory-24.3.2-p41"></a>
Neither example reconstructs a UVS observation. The 12° viewing angle does not fix $\delta$, because the telescope can point to the side of the Sun as well as above it. The real view was also 1° wide [[7]](#optical "Sharma et al. (2021) · manuscript p. 4 · Field of view."), which spans about 4.6 km at the horizon from 20 km up. That is too coarse to show either layer as a separate band. No instrument reported a layer like ours.

### Back to the boots

<a id="theory-24.3.2-p22"></a>
Could dust still be drifting around an astronaut's boots? The measurements leave that possibility open. For 0.1 µm grains near sunrise, nearly still and with the assumed impact yield, LDEX leaves little room for a dense cloud that is both tall and widespread. UVS saw no clear sign of dust lower down, but a layer that stays below the first sunlit point on its view would add no light. Neither search established whether dust was present in the first few meters above the ground.

| Search for 0.1 µm grains | Sample | Limit at 3 km |
| --- | --- | --- |
| LDEX current | Active seconds in five minutes around sunrise, typical of many crossings | About 100 m⁻³ in the solar wind |
| UVS light | Sunlit dust along a slanting line | About 1,500 m⁻³ from the text, roughly 4,000 from Fig. 10 |

<a id="theory-24.3.2-p42"></a>
The LDEX estimate assigns all leftover current to nearly still dust grains with the laboratory yield. A track average also needs fair sampling. No confidence level is given. The UVS limit is stated as 95% for a 1 km scale height and a scattering model.

<a id="theory-24.3.2-p23"></a>
> When a report says that no dust was found, ask how large the grains were, where the instrument looked and what turned its signal into a number. Then ask what could still be hiding outside those answers.

<a id="theory-24.3.2-p24"></a>
A [third size channel](../climate/inverse-problems.md#theory-9.7.2-p17) can reveal a contrast the first two miss. Here the missing contrast is between a shallow layer and no dust at all. To test for dust at boot height, place a sensor there calibrated for slowly moving grains. Measure through sunrise and sunset with a control for ions. Some of that dust may also ride a boot into the cabin, where grains meet air. If a boot leaves a print, [did any dust enter the air](lunar-surface-to-cabin-air.md#theory-24.4.1-p2)?

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="instrument"></a>
[1] M. Horányi, Z. Sternovsky, M. Lankton and others (2014). The Lunar Dust Experiment (LDEX) onboard the Lunar Atmosphere and Dust Environment Explorer (LADEE) mission. *Space Science Reviews* 185, 93–113. [doi:10.1007/s11214-014-0118-7](https://doi.org/10.1007/s11214-014-0118-7). [Author-hosted copy](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/14_horanyi_a.pdf), with [impact charge, p. 97](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/14_horanyi_a.pdf#page=5), [grids, p. 99](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/14_horanyi_a.pdf#page=7), [laboratory pulse, p. 103](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/14_horanyi_a.pdf#page=11) and [calibration, p. 107](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/14_horanyi_a.pdf#page=15).
Return to [the impact pulse](#theory-24.3.1-p1), [the laboratory grain](#theory-24.3.1-p19), [the mass error](#theory-24.3.1-p5), [the grids](#theory-24.3.1-p9) or [the pointing](#theory-24.3.1-p21).

<a id="sis"></a>
[2] D. James and J. Szalay (25 June 2015). *LADEE Mission LDEX Software Interface Specification*, Revision E. NASA Planetary Data System, Small Bodies Node. [Archived PDF](https://sbnarchive.psi.edu/pds4/ldex/ladee_ldex_20240411/document/ldex_pds_sis_reve.pdf), with [both charges, p. 14](https://sbnarchive.psi.edu/pds4/ldex/ladee_ldex_20240411/document/ldex_pds_sis_reve.pdf#page=14), [calibration, p. 15](https://sbnarchive.psi.edu/pds4/ldex/ladee_ldex_20240411/document/ldex_pds_sis_reve.pdf#page=15) and [density, pp. 19–20](https://sbnarchive.psi.edu/pds4/ldex/ladee_ldex_20240411/document/ldex_pds_sis_reve.pdf#page=19).
Return to [the image charge](#theory-24.3.1-p2), [the calibration](#theory-24.3.1-p4), [the density derivation](#theory-24.3.1-p23), [the table's assumptions](#theory-24.3.1-p17), [the test grains](#theory-24.3.2-p30) or [the smallest calibrated mass](#theory-24.3.2-p31).

<a id="cloud"></a>
[3] M. Horányi, J. R. Szalay, S. Kempf and others (2015). A permanent, asymmetric dust cloud around the Moon. *Nature* 522, 324–326. [doi:10.1038/nature14479](https://doi.org/10.1038/nature14479). [Author-hosted copy](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/15_horanyi_a.pdf), with [hit rate, p. 324](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/15_horanyi_a.pdf#page=1) and [Methods, PDF p. 4](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/15_horanyi_a.pdf#page=4).
Return to [the swept volume](#theory-24.3.1-p8), [the arrival angle](#theory-24.3.1-p21) or [the smaller grain](#theory-24.3.1-p18).

<a id="terminator"></a>
[4] J. R. Szalay and M. Horányi (2015). The search for electrostatically lofted grains above the Moon with the Lunar Dust Experiment. *Geophysical Research Letters* 42, 5141–5146. [doi:10.1002/2015GL064324](https://doi.org/10.1002/2015GL064324). [Author-hosted copy](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/15_szalay_a.pdf), cited by PDF page. [Yield and voltage settings, p. 2](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/15_szalay_a.pdf#page=2), [current model, p. 4](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/15_szalay_a.pdf#page=4) and [limits, p. 5](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/15_szalay_a.pdf#page=5). The value of 79 m⁻³, the changed radii and speeds, the 5% patch, the 2,000 m⁻³ at a 1 km scale height and the densities allowed by each scale height are our calculations.
Return to [the effective area](#theory-24.3.1-p9), [the small grains](#theory-24.3.2-p1), [the typical current](#theory-24.3.2-p2), [the voltage change](#theory-24.3.2-p3), [the changed inputs](#theory-24.3.2-p5), [the typical limit](#theory-24.3.2-p6), [the geotail](#theory-24.3.2-p29), [the slow ions](#theory-24.3.2-p9), [the flight path](#theory-24.3.2-p33) or [the tall cloud](#theory-24.3.2-p13).

<a id="density"></a>
[5] J. Szalay and D. James (2015). Lunar dust density, mission average. In *LADEE Lunar Dust Experiment Bundle*, release 2024-04-11. NASA Planetary Data System. [doi:10.26033/06sf-na65](https://doi.org/10.26033/06sf-na65). [Data table](https://sbnarchive.psi.edu/pds4/ldex/ladee_ldex_20240411/data_derived/ldex_ltden_pds_derived.tab) and [label](https://sbnarchive.psi.edu/pds4/ldex/ladee_ldex_20240411/data_derived/ldex_ltden_pds_derived.xml).
Return to [the delivered value](#theory-24.3.1-p15) or [the shifted field](#theory-24.3.1-p24).

<a id="current"></a>
[6] J. Szalay and D. James (2015). Current data in *LADEE Lunar Dust Experiment Bundle*, release of 11 April 2024. NASA Planetary Data System, Small Bodies Node. [doi:10.26033/06sf-na65](https://doi.org/10.26033/06sf-na65). [Label for the current file, 2013 days 297–304](https://sbnarchive.psi.edu/pds4/ldex/ladee_ldex_20240411/data_calibrated/current/current_13297_13304.xml).
Return to [the units of current](#theory-24.3.2-p2).

<a id="optical"></a>
[7] H. Sharma, M. M. Hedman, D. H. Wooden, A. Colaprete and A. M. Cook (2021). Constraining low-altitude lunar dust using the LADEE-UVS data. *Journal of Geophysical Research: Planets* 126, e2021JE006935. [doi:10.1029/2021JE006935](https://doi.org/10.1029/2021JE006935). [Author manuscript](https://arxiv.org/abs/2110.12943), cited by manuscript page. [Geometry, p. 5](https://arxiv.org/pdf/2110.12943v1#page=5), [surface limit, p. 16](https://arxiv.org/pdf/2110.12943v1#page=16), [Fig. 9 and the 3 km limit, p. 17](https://arxiv.org/pdf/2110.12943v1#page=17) and [Fig. 10, p. 18](https://arxiv.org/pdf/2110.12943v1#page=18). The published text keeps the 31,000 and 1,500 values. We have not compared its figures with the manuscript's.
Return to [the viewing geometry](#theory-24.3.2-p14), [the filtered signal](#theory-24.3.2-p36), [the surface limit](#theory-24.3.2-p15), [the disagreement](#theory-24.3.2-p16), [the shadow](#theory-24.3.2-p20), [the altitudes probed](#theory-24.3.2-p38) or [the field of view](#theory-24.3.2-p41).

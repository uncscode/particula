---
theorySection: true
theorySymbols:
  x: local-organic-mole-fraction@theory-4.2.1-p1
  μ: local-chemical-potential@theory-4.2.1-p2
  a: local-component-activity@theory-4.2.1-p2
  γ: local-activity-coefficient@theory-4.2.1-p2
  R: local-molar-gas-constant@theory-4.2.1-p2
  T: local-temperature@theory-4.2.1-p2
  χ: local-interaction-parameter@theory-4.2.1-p3
  G: local-mixing-gibbs-energy@theory-4.2.1-p6
  n: local-amount-of-substance@theory-4.2.1-p6
  f: local-molar-mixing-energy@theory-4.2.2-p1
  δ: local-composition-step@theory-4.2.2-p4
  s: local-organic-rich-mole-share@theory-4.2.3-p3
  t: local-tangent-line@theory-4.2.3-p8
  m: local-centered-composition@theory-4.2.3-p10
description: Find out how a mixed liquid can resist every small change in composition and still lower its free energy by becoming two liquids, then predict what a weaker interaction does.
---

# 4.2 Nonideal mixtures and phase separation

<a id="theory-4.2"></a>
<a id="theory-4.2-fig1"></a>
![Three rows ordered by free energy hold the same mixture of water and organic. Two liquids of slightly different composition are higher than one mixed liquid. A large water-rich liquid and a small organic-rich liquid together are lowest.](../../images/nonideal-mixtures/toc.svg)

<a id="theory-4.2-p1"></a>
Can a mixed liquid resist every small change in composition and still have a lower free energy as two liquids? Take a model liquid at 25 °C in which one molecule in five is organic and the rest are water. We choose how strongly the two resist mixing, and the numbers below hold for that choice ($\chi=2.5$). At fixed temperature and pressure, a closed liquid can change on its own only if its Gibbs energy, called free energy here, falls. Divide the liquid into equal halves and exchange a little organic for the same number of water molecules. The free energy rises, so the exchange fades. Now rearrange the same molecules into two very different liquids, one about 14% organic and the other about 86%. The free energy falls by 8.92 J per mole of mixture. At 50% organic, even a small exchange lowers it. At 10%, no split lowers it. These energies show which state is lower, not how long a liquid takes to reach it.

## Knowledge graph

<a id="theory-4.2-fig2"></a>
<img src="../../images/nonideal-mixtures/graph.svg" width="360" alt="Concept map of a water and organic liquid in a model with interaction strength χ of 2.5 at fixed temperature and pressure. Teal circles are water and rust diamonds are organic. Random mixing favors one liquid. Costly contacts between unlike neighbors favor two liquids, which can coexist only if χ exceeds 2. The central panel has 20 percent organic by mole. Three drawings of the liquid sit on shelves whose height orders free energy. A small exchange of molecules between two halves sits higher than one mixed liquid, so it fades. Two separate liquids sit lower, with 92 percent of all molecules in the water-rich liquid and 8 percent in the organic-rich liquid. Those are shares of the molecules. By composition, the water-rich liquid is 14 percent organic and the organic-rich liquid is 86 percent organic. The strip for the 8 percent share is drawn to scale and is too narrow for sample molecules. The mixture is metastable. It resists small changes even though two liquids have lower free energy. Forming a nucleus is a barrier that holds back this split. Adding organic leads to a second panel at 50 percent. There the small exchange sits lower than the mixed liquid, so it grows, and the same two liquids, now in equal amounts, sit lower still. This unstable range runs from about 28 to 72 percent organic. Within it, the bulk liquid has no nucleation barrier to separating. Slow diffusion can delay either split. A nucleation barrier can also delay salt crystals, which are a solid phase. Shelf heights show order only.">

<a id="theory-4.2-p2"></a>
Each shelf holds the same water and organic in a different arrangement, and a lower shelf means lower free energy. The *interaction parameter* $\chi$ measures how costly contacts between water and organic are. Here it is 2.5. Box width shows the amount of liquid, and the symbols only sample its composition. At 20% organic, the small organic-rich part holds 8% of all the molecules but is itself about 86% organic. The mixed liquid is *metastable*. It resists small changes although two liquids have lower free energy. At 20% organic, separation from a uniform liquid starts with a nucleus, a small region of the new liquid. At first its new surface costs more energy than the new liquid gains, and that is the barrier. Our model covers only the bulk liquids and leaves out the surface cost. At 50% organic a small exchange already lowers the bulk free energy, so there is no such barrier. Slow diffusion can delay either split. Why does the same small exchange raise the free energy at one composition and lower it at another?

<a id="theory-4.2.1"></a>
## 4.2.1 Chemical potential and activity coefficients

<a id="theory-4.2.1-p1"></a>
The answer lies in the shape of a free-energy curve, which we build from activities. [Section 4.1](vapor-pressure.md#theory-4.1.2-p2) chose a drop’s water activity and asked which way water would move. Now let composition set the activity. **We also switch the meaning of $x$.** In §4.1 it was the mole fraction of water. Here $x$ is the mole fraction of the organic, and water has $1-x$. The liquid is closed at fixed temperature and pressure, so the total amount of each substance is fixed. Surfaces are flat, and we leave out the energy of any surface between two liquids.

<a id="theory-4.2.1-p2"></a>
To compare one liquid with two, we need to know which way each substance would move between them. The *chemical potential* $\mu$ of a substance, in J mol⁻¹, is the change in the liquid’s free energy per mole of that substance added, with temperature, pressure and the other amount held fixed. A substance tends to move from higher $\mu$ to lower, and it is in balance when $\mu$ is equal in both liquids. The *activity* $a$, a pure number, expresses $\mu$ relative to the pure liquid with a flat surface, marked with a star, at the same temperature $T$ and pressure. That pure liquid has an activity of 1. With the molar gas constant $R=8.314462618$ J mol⁻¹ K⁻¹ and an activity coefficient $\gamma$ for each substance [[1]](#zuend "Zuend (2022), in Topping & Bane, eds. · §3.1.1.2, p. 81, Eq. 3.6 and following text · Chemical potential from activity, with the pure liquid as reference."),

<a id="theory-4.2.1-eq1"></a>
[Equation 4.2.1.1](#theory-4.2.1-eq1)

$$
\begin{aligned}
\mu_\text{org}-\mu_\text{org}^{*}&=RT\ln a_\text{org}, \\[4pt]
\mu_\text{w}-\mu_\text{w}^{*}&=RT\ln a_\text{w}, \\[4pt]
a_\text{org}&=\gamma_\text{org}\,x, \\[4pt]
a_\text{w}&=\gamma_\text{w}(1-x) .
\end{aligned}
$$

<a id="theory-4.2.1-p3"></a>
We need a rule for $\gamma$. The simplest useful one is the *regular solution*. It assumes that molecules of similar size and shape mix at random. A contact between water and organic can still cost more energy than the average of a water–water and an organic–organic contact [[2]](#devoe "DeVoe (2020) · §11.1.5, pp. 310–311, footnote 4 and Eqs. 11.1.29–11.1.34 · Random mixing of similar molecules, and the regular solution with zero excess volume and entropy. Our χ is the book’s (2k_AB − k_AA − k_BB)/RT."). One pure number, the interaction parameter $\chi$, sets that cost relative to $RT$. It is positive when unlike contacts cost more. The model then gives

<a id="theory-4.2.1-eq2"></a>
[Equation 4.2.1.2](#theory-4.2.1-eq2)

$$
\ln\gamma_\text{org}=\chi(1-x)^2,\qquad
\ln\gamma_\text{w}=\chi x^2 .
$$

<a id="theory-4.2.1-p4"></a>
We choose $\chi=2.5$ to illustrate the mechanism. It is not a fit to any substance. At $x=0.20$ most of an organic molecule’s neighbors are water, so $\gamma_\text{org}=4.95$. Water mostly meets water, and $\gamma_\text{w}=1.11$. The activities are $a_\text{org}=0.991$ and $a_\text{w}=0.884$. With $\chi=0$ mixing is ideal, both coefficients are 1 and the activities are simply 0.20 and 0.80.

<a id="theory-4.2.1-p5"></a>
The organic is only a fifth of the molecules, yet it is almost as ready to leave as it would be from pure organic. Does that force it out? An activity above 1 would show that one mixed liquid is not the lowest state. The organic would then have a higher chemical potential than in its own pure liquid, and moving some there would lower the free energy. But a mixture can separate without an activity above 1 [[1]](#zuend "Zuend (2022) · §3.4.1, pp. 97–98, and Fig. 3.3(b), p. 96 · Activity above one is sufficient, not necessary, for liquid–liquid phase separation."). Both activities here are below 1, so we have to compare free energies.

<details class="theory-proof">
<summary>Show full derivation · Both chemical potentials from one Gibbs energy</summary>

<a id="theory-4.2.1-p6"></a>
Let $n_\text{org}$ and $n_\text{w}$ be the amounts in moles and $n$ their sum. Let $G$ be the Gibbs energy of the mixture minus that of the separate pure liquids. It has an ideal mixing part and the regular-solution excess [[2]](#devoe "DeVoe (2020) · §§11.1.1–11.1.3, pp. 305–307, Eqs. 11.1.4, 11.1.8 and 11.1.14, and p. 311, Eq. 11.1.34 · Gibbs energy of mixing, its ideal value and the regular-solution excess.").

<a id="theory-4.2.1-eq3" tabindex="-1"></a>
[Equation 4.2.1.3](#theory-4.2.1-eq3) · Gibbs energy of the whole mixture

$$
\begin{aligned}
\frac{G}{RT}&=n_\text{org}\ln\frac{n_\text{org}}{n} \\[4pt]
&\quad{}+n_\text{w}\ln\frac{n_\text{w}}{n} \\[4pt]
&\quad{}+\chi\,\frac{n_\text{org}n_\text{w}}{n} .
\end{aligned}
$$

<a id="theory-4.2.1-p7"></a>
A chemical potential is the change in Gibbs energy per mole added, with the other amount held fixed. Differentiate with respect to $n_\text{org}$. The logarithms give $\ln(n_\text{org}/n)+1-n_\text{org}/n-n_\text{w}/n$, and the last three terms cancel. The interaction term gives $\chi n_\text{w}/n-\chi n_\text{org}n_\text{w}/n^2=\chi(n_\text{w}/n)^2$. Repeat for water by exchanging the labels.

<a id="theory-4.2.1-eq4" tabindex="-1"></a>
[Equation 4.2.1.4](#theory-4.2.1-eq4) · Both chemical potentials

$$
\begin{aligned}
\frac{\mu_\text{org}-\mu_\text{org}^{*}}{RT}&=\ln x+\chi(1-x)^2, \\[4pt]
\frac{\mu_\text{w}-\mu_\text{w}^{*}}{RT}&=\ln(1-x)+\chi x^2 .
\end{aligned}
$$

<a id="theory-4.2.1-p8"></a>
Compare with [Equation 4.2.1.1](#theory-4.2.1-eq1) to read off the activity coefficients. DeVoe’s Eq. 11.1.37 gives the same pair when the asymmetry term $b$ is zero [[2]](#devoe "DeVoe (2020) · §11.1.5, p. 312, Eq. 11.1.37 with b = 0 and a = χRT · Activity coefficients of both components."). As a check, each coefficient goes to 1 as its own liquid becomes pure.

</details>

<a id="theory-4.2.2"></a>
## 4.2.2 Free energy and local stability

<a id="theory-4.2.2-p1"></a>
The *molar Gibbs energy of mixing* is the free energy of one mole of mixture minus that of its separate pure liquids. Divide it by $RT$ and call the result $f$, a pure number. The free energy of a liquid is the amount of each substance times its chemical potential, added up. Per mole of mixture, this gives $f=x\ln a_\text{org}+(1-x)\ln a_\text{w}$. For $0<x<1$, the regular solution [[3]](#noid "Mandalaparthy & Noid (2022) · arXiv v1, p. 43, Eq. 87 · Same mixing terms for a lattice model, per site. We omit its pure-component terms.") gives

<a id="theory-4.2.2-eq1"></a>
[Equation 4.2.2.1](#theory-4.2.2-eq1)

$$
\begin{aligned}
f(x)&=x\ln x+(1-x)\ln(1-x) \\[4pt]
&\quad{}+\chi x(1-x) .
\end{aligned}
$$

<a id="theory-4.2.2-p2"></a>
The first line, the *ideal* part, is negative and favors mixing. The last term, the *excess* part, is the cost of unlike contacts. Exchanging $x$ and $1-x$ leaves both unchanged, so $f(x)=f(1-x)$ and the curve is symmetric about $x=0.5$. At $x=0.20$ the two parts are −0.500 and +0.400, so $f=-0.100$. Mixing still beats two *pure* liquids, but the mixture could also become two *mixed* liquids.

<a id="theory-4.2.2-p3"></a>
Begin with the small exchange from the map and call it a *nudge*. Divide the liquid into equal halves. Move a little organic one way and the same number of water molecules the other way. The halves stay equal in moles, and one gains the organic that the other loses. If the curve $f(x)$ bends upward, the average of the two halves lies above the starting point and the nudge raises the free energy. If it bends downward, the nudge lowers it. For a small enough nudge, the sign of the *curvature*, the second derivative $f''$, decides [[4]](#carter "Carter (2002) · MIT 3.00, Lecture 32, pp. 223–224, Eq. 32-17 and Figs. 32-7 and 32-9 · Small composition fluctuations for negative and positive curvature.").

<a id="theory-4.2.2-eq2"></a>
[Equation 4.2.2.2](#theory-4.2.2-eq2)

$$
f''(x)=\frac{1}{x(1-x)}-2\chi .
$$

| Organic, $x$ | $f$ | $f''$ | Nudge |
| ---: | ---: | ---: | --- |
| 0.10 | −0.1001 | +6.11 | raises $f$ |
| 0.20 | −0.1004 | +1.25 | raises $f$ |
| 0.50 | −0.0681 | −1.00 | lowers $f$ |

<details class="theory-proof">
<summary>Show full derivation · A nudge tests the curvature</summary>

<a id="theory-4.2.2-p4"></a>
Let one half have composition $x-\delta$ and the other $x+\delta$, where $\delta$ is a small change in mole fraction. For example, start with 100 molecules in each half at $x=0.20$ and swap one organic molecule for one water molecule. The halves then hold 19 and 21 organic molecules in 100, so $\delta=0.01$. The total amounts are unchanged. Expand $f$ about $x$. The terms linear in $\delta$ cancel between the halves.

<a id="theory-4.2.2-eq3" tabindex="-1"></a>
[Equation 4.2.2.3](#theory-4.2.2-eq3) · Free-energy change of a nudge

$$
\begin{aligned}
\Delta f&=\tfrac{1}{2}\left[f(x-\delta)+f(x+\delta)\right] \\[4pt]
&\quad{}-f(x) \\[4pt]
&\approx\tfrac{1}{2}f''(x)\,\delta^2 .
\end{aligned}
$$

<a id="theory-4.2.2-p5"></a>
Differentiate Equation 4.2.2.1 twice to supply the curvature.

<a id="theory-4.2.2-eq4" tabindex="-1"></a>
[Equation 4.2.2.4](#theory-4.2.2-eq4) · Slope and curvature

$$
\begin{aligned}
f'(x)&=\ln\frac{x}{1-x}+\chi(1-2x), \\[4pt]
f''(x)&=\frac{1}{x}+\frac{1}{1-x}-2\chi .
\end{aligned}
$$

<a id="theory-4.2.2-p6"></a>
The two reciprocals add to $1/[x(1-x)]$. Check with $\delta=0.01$. Direct evaluation gives $\Delta f=+6.26\times10^{-5}$ at $x=0.20$ and $-5.00\times10^{-5}$ at $x=0.50$. The approximation gives $+6.25\times10^{-5}$ and $-5.00\times10^{-5}$. If the two parts are unequal, a small enough nudge still gives $\Delta f$ the sign of $f''$, provided $f''$ is not zero. Where it is zero, higher terms decide, as [§4.2.4](#theory-4.2.4-p4) shows.

</details>

<a id="theory-4.2.2-p7"></a>
For ideal mixing, $\chi=0$ and the curvature is positive at every composition. Unlike contacts can turn it negative, first in the middle, where $1/[x(1-x)]$ has its smallest value, 4. A negative curvature therefore requires $\chi$ above 2. Our liquid at $x=0.20$ passes the nudge test. So does the one at 0.10. Are both safe? A nudge compares only neighboring compositions.

<a id="theory-4.2.3"></a>
## 4.2.3 Coexistence and the common tangent

### Compare distant liquids

<a id="theory-4.2.3-p1"></a>
Choose any two points on the curve and join them with a straight line. The line gives the free energy per mole of a pair of liquids with those compositions, for every overall composition in between. Splitting lowers the free energy wherever that line passes below the curve. If any line does, the lowest one touches the curve at two points and nowhere rises above it. It is the *common tangent*, and the compositions where it touches, the *tangent points*, are those of the coexisting liquids [[2]](#devoe "DeVoe (2020) · §11.1.6, pp. 312–313, Fig. 11.4 and Eqs. 11.1.38–11.1.40 · Common tangent, equal chemical potentials and the free energy of the separated mixture.").

<a id="theory-4.2.3-fig1"></a>
<img src="../../images/nonideal-mixtures/plot.svg" width="415" alt="Two stacked plots of mixing free energy divided by RT against organic mole fraction from 0 to 1. In the upper plot, the ideal curve is a single deep bowl reaching −0.693 at 0.5, while the curve for interaction parameter 2.5 stays between 0 and about −0.104. The lower plot enlarges the second curve. It has two equal minima, at the coexisting compositions 0.145 and 0.855, separated by a hump that peaks at −0.068. A dashed horizontal tangent joins the minima at −0.104. Squares at 0.276 and 0.724 mark the spinodals. A dot at 0.20 sits on the upward-curving part, 0.0036 above the tangent. A strip below labels the single liquid stable outside the coexisting compositions, metastable between each of them and the nearer spinodal, and unstable between the spinodals.">

[**Figure 4.2.3.1.**](#theory-4.2.3-fig1) Both panels plot $f$, the mixing free energy divided by $RT$. Top, ideal mixing gives one bowl, and no straight line between two points passes below it. Bottom, the curve for $\chi=2.5$ on an enlarged vertical scale. The dashed tangent touches it at the two coexisting compositions (diamonds). Between them, the liquid at $x=0.20$ (dot) sits where the curve bends upward, yet it lies 0.0036 above the tangent. Squares mark the spinodals, where the curvature changes sign. The strip names three ranges that [§4.2.4](#theory-4.2.4-p1) defines. The curves are calculated for an illustrative model and contain no surface energy or rate.

<a id="theory-4.2.3-p2"></a>
Extend any tangent to $x=0$ and $x=1$. Its heights there are $\ln a_\text{w}$ and $\ln a_\text{org}$ for the liquid where it touches. One line that touches twice gives both liquids the same two activities. Water then has the same chemical potential in both liquids, and so does the organic. Equality of one alone is not enough. Call the water-rich composition $x_1$ and the organic-rich composition $x_2$. Because $f(x)=f(1-x)$, the tangent here is horizontal and $x_2=1-x_1$. Setting the slope of $f$ to zero gives the next equation, where $x$ is a trial composition. For $\chi>2$ its two solutions are $x_1$ and $x_2$ [[3]](#noid "Mandalaparthy & Noid (2022) · arXiv v1, p. 43, Eq. 90 · Coexistence curve of the regular solution, rearranged.")

<a id="theory-4.2.3-eq1"></a>
[Equation 4.2.3.1](#theory-4.2.3-eq1)

$$
\ln\frac{x}{1-x}=\chi(2x-1),\qquad x\ne\tfrac12 .
$$

<a id="theory-4.2.3-p3"></a>
No algebra isolates $x$, so solve numerically. At $\chi=2.5$ the left side minus the right is −0.197 at $x=0.10$ and +0.114 at 0.20, so a solution lies between them. Halving the interval repeatedly gives $x_1=0.1448$, and reflection gives $x_2=0.8552$, the 14% and 86% of the opening. For another $\chi$ above 2, search between zero and the lower composition where $f''=0$, from [Equation 4.2.4.1](#theory-4.2.4-eq1). The difference is negative near zero, rises throughout that range and ends positive, so it crosses zero once. The excluded $x=0.5$ also satisfies the equation, but it is the central peak. The coexisting compositions depend on $\chi$ but not on how much organic we started with. From here $x$ is again the overall composition, whether the mixture is one liquid or two. It sets how much of each liquid there is. Let $s$ be the share of all molecules that end up in the organic-rich liquid. Counting organic molecules gives the *lever rule* [[1]](#zuend "Zuend (2022) · §3.4.1.4, p. 113, Eq. 3.32 · Molar share of a phase from overall and coexisting mole fractions."),

<a id="theory-4.2.3-eq2"></a>
[Equation 4.2.3.2](#theory-4.2.3-eq2)

$$
s=\frac{x-x_1}{x_2-x_1},\qquad x_1\le x\le x_2 .
$$

<a id="theory-4.2.3-p4"></a>
For $x=0.20$, $s=0.0777$. About 8% of the molecules form the organic-rich liquid, and the other 92% form the water-rich liquid. These are shares of moles. Heavier organic molecules would make the organic-rich share of mass larger. The free energy falls from $f=-0.1004$ to the tangent at −0.1040, a change of −0.0036. Multiply the unrounded change by $RT=2{,}479$ J mol⁻¹ at 298.15 K to get −8.92 J per mole of mixture. At $x=0.50$ the shares are equal and the same calculation gives −88.9 J per mole. The two liquids cannot average to $x=0.10$, where one liquid is already the lowest state.

<details class="theory-proof">
<summary>Show full derivation · Why the tangent gives the lowest free energy</summary>

<a id="theory-4.2.3-p5"></a>
**Equal chemical potentials mean one tangent.** Insert $f$ and $f'$ into the two combinations below and compare with [Equation 4.2.1.4](#theory-4.2.1-eq4).

<a id="theory-4.2.3-eq3" tabindex="-1"></a>
[Equation 4.2.3.3](#theory-4.2.3-eq3) · Activities as tangent intercepts

$$
\begin{aligned}
\ln a_\text{org}&=f+(1-x)f', \\[4pt]
\ln a_\text{w}&=f-xf' .
\end{aligned}
$$

<a id="theory-4.2.3-p6"></a>
The tangent at $x$ meets the right and left edges of the plot at these log activities [[2]](#devoe "DeVoe (2020) · §11.1.6, p. 312 · Tangent intercepts equal the chemical potentials relative to the pure liquids."). If two liquids share both activities, their tangents share both intercepts and are the same line. The reverse also holds. In general the line is tilted. For two compositions between the pure ends,

<a id="theory-4.2.3-eq4" tabindex="-1"></a>
[Equation 4.2.3.4](#theory-4.2.3-eq4) · Common tangent, for any curve

$$
f'(x_1)=f'(x_2)=\frac{f(x_2)-f(x_1)}{x_2-x_1} .
$$

<a id="theory-4.2.3-p7"></a>
**The line gives the free energy of the pair.** The organic balance is $x=(1-s)x_1+s\,x_2$, which rearranges to the lever rule. The free energy of the pair is the same weighted average of $f(x_1)$ and $f(x_2)$, so it falls on the straight line at $x$.

<a id="theory-4.2.3-p8"></a>
**No pair goes below the tangent.** Let $t(x)$ be the height of a common tangent that nowhere rises above $f$. Take any pair of liquids, with compositions $x_\text{A}$ and $x_\text{B}$ and mole shares $1-s$ and $s$, whose average composition is $x$.

<a id="theory-4.2.3-eq5" tabindex="-1"></a>
[Equation 4.2.3.5](#theory-4.2.3-eq5) · A supporting line bounds every split

$$
\begin{aligned}
&(1-s)f(x_\text{A})+s f(x_\text{B}) \\[4pt]
&\quad\ge(1-s)\,t(x_\text{A}) \\[4pt]
&\qquad{}+s\,t(x_\text{B}) \\[4pt]
&\quad=t(x) .
\end{aligned}
$$

<a id="theory-4.2.3-p9"></a>
The equality holds because $t$ is a straight line. The same argument covers three or more liquids. For $x$ from $x_1$ to $x_2$ the coexisting pair reaches the bound, so nothing beats it. Outside that range the pair cannot average to $x$, and we need [another argument](#theory-4.2.3-p18).

<a id="theory-4.2.3-p10"></a>
**Find the tangent points in the symmetric model.** Exchanging $x$ and $1-x$ leaves $f$ unchanged. Two mirror-image compositions have equal $f$, so a line joining them is flat and Equation 4.2.3.4 becomes $f'=0$. That is [Equation 4.2.3.1](#theory-4.2.3-eq1). To count its solutions, measure composition from the center with $m=2x-1$. For $0<|m|<1$, expand the logarithm and divide by $m$.

<a id="theory-4.2.3-eq6" tabindex="-1"></a>
[Equation 4.2.3.6](#theory-4.2.3-eq6) · One mirror pair when χ exceeds 2

$$
\begin{aligned}
\ln\frac{1+m}{1-m}&=\chi m, \\[4pt]
2+\frac{2m^2}{3}+\frac{2m^4}{5}+\cdots&=\chi .
\end{aligned}
$$

<a id="theory-4.2.3-p11"></a>
The left side of the last line rises from 2 without limit as $m^2$ goes from 0 to 1. It therefore equals $\chi$ for exactly one value of $m^2$ if $\chi>2$. It never does if $\chi\le2$, which includes zero and negative values. For $\chi>2$, between the two solutions $f$ first rises to a peak at $x=0.5$ and then falls. Outside them it rises toward both edges. The solutions are its lowest points, so the flat line through them nowhere passes above $f$, as the bound requires. The root at $x=0.5$ is the peak, which is why we excluded it.

<a id="theory-4.2.3-p18"></a>
**One liquid is lowest outside the tangent points.** Keep $\chi>2$. The slope $f'$ is zero at $x_1$ and again at the central peak, so the curvature must pass through zero between them. It is positive near the pure ends and changes sign only once on each side of the center, because $1/[x(1-x)]$ falls steadily toward $x=0.5$. The curve therefore bends upward all the way from each pure end to its tangent point. Now replace the part between the tangent points with the flat line. The pieces meet with the same slope, zero, so the joined curve never bends downward. It nowhere lies above $f$. Any split has at least the average height of the joined curve at its compositions, and that average is at least the height of the joined curve at $x$. Outside the tangent points this height is $f(x)$ itself, so no split goes lower. For $\chi\le2$ the curvature is never negative, and the same argument applied to $f$ covers every composition.

<a id="theory-4.2.3-p12"></a>
Check with [Equation 4.2.1.4](#theory-4.2.1-eq4). At 0.1448 and at 0.8552, $\ln a_\text{org}$ and $\ln a_\text{w}$ all equal −0.1040, the height of the flat tangent at both edges. The match between water and organic is a result of the symmetry. Water and organic have different reference liquids, so their equal activities do not mean equal chemical potentials. Equilibrium requires only that each substance match itself across the two liquids.

</details>

### What the air would notice

<a id="theory-4.2.3-p13"></a>
So far the liquid has been closed. Now let only water move between the liquid and the air. Hold the air’s [saturation ratio](vapor-pressure.md#theory-4.1.1-p3) fixed. As in §4.1, treat the vapor as an ideal gas at the liquid’s temperature and keep the surface flat, so the saturation ratio at balance equals the water activity. The mixed liquid at $x=0.20$ has a water activity of 0.884. After the split it is about 0.901 in both liquids. At a saturation ratio of 0.89, the unsplit liquid would start to gain water and the split one would start to lose it, although their overall composition is the same.

<a id="theory-4.2.3-p14"></a>
The organic stays in the liquid, so $x$ moves as water comes and goes. At fixed temperature and pressure, both liquids of this model coexist at one water activity, about 0.901. Hold the air above that coexistence value but below 1, and the liquid takes up water until the organic-rich part is gone. Hold it below, and water leaves until the water-rich part is gone. The liquid that remains adjusts until its own activity matches the air. At exactly the coexistence value, the vapor cannot tell us how much of each liquid is present.

### Weaken the interaction

<a id="theory-4.2.3-p15"></a>
Return to the closed liquid at $\chi=2.5$, with $x$ fixed. The script below tries every pair of grid points that brackets an overall composition and reports the pair with the lowest free energy. We supply the excess part, $\chi x(1-x)$, and Particula’s helper adds the ideal part, both divided by $RT$ [[2]](#devoe "DeVoe (2020) · §11.1.2, p. 306, Eq. 11.1.8, and §11.1.3, p. 307, Eq. 11.1.14 · Ideal molar Gibbs energy of mixing and the definition of the molar excess. We divide both by RT."). To test your own case, change `interaction` and `overall` in the two loops. Keep `overall` strictly between 0.001 and 0.999 so the grid has points on both sides. Now lower $\chi$ from 2.5 to 2.1. The curvature at $x=0.20$ goes up, from 1.25 to 2.05. Can that liquid still lower its free energy by splitting? What about $x=0.50$? Decide before you read the output.

```python
import numpy as np
import particula as par

fractions = np.arange(1, 1000) / 1000  # organic mole fraction, trial liquids


def mixing_energy(organic_fraction, interaction):
    """Return mixing free energy per mole of mixture, divided by RT."""
    excess_energy = interaction * organic_fraction * (1 - organic_fraction)
    _, energy = par.activity.get_gibbs_free_energy_of_mixing(
        organic_fraction, excess_energy
    )
    return energy


print("  chi       x  curvature (split-one)/RT   best pair")
for interaction in (2.5, 2.1, 0.0):
    for overall in (0.10, 0.20, 0.50):
        curvature = 1 / (overall * (1 - overall)) - 2 * interaction
        # Try every pair of liquids that brackets the overall composition.
        poorer = fractions[fractions < overall][:, None]
        richer = fractions[fractions > overall][None, :]
        richer_share = (overall - poorer) / (richer - poorer)
        change = (
            (1 - richer_share) * mixing_energy(poorer, interaction)
            + richer_share * mixing_energy(richer, interaction)
            - mixing_energy(overall, interaction)
        )
        row, column = np.unravel_index(change.argmin(), change.shape)
        result = "   none lower"
        best = change[row, column]
        if best < 0:
            pair = f"{poorer[row, 0]:.3f}, {richer[0, column]:.3f}"
            result = f"{best:+13.4g}   {pair}"
        state = f"{interaction!s:>5}  {overall!s:>6}  {curvature:+9.4g}"
        print(f"{state}  {result}")
```

```text
  chi       x  curvature (split-one)/RT   best pair
  2.5     0.1     +6.111     none lower
  2.5     0.2      +1.25      -0.003597   0.145, 0.855
  2.5     0.5         -1       -0.03585   0.145, 0.855
  2.1     0.1     +6.911     none lower
  2.1     0.2      +2.05     none lower
  2.1     0.5       -0.2      -0.001768   0.315, 0.685
  0.0     0.1     +11.11     none lower
  0.0     0.2      +6.25     none lower
  0.0     0.5         +4     none lower
```

<a id="theory-4.2.3-p16"></a>
At $\chi=2.1$ the mixture at 0.20 stays mixed, while 0.50 still splits. The tangent points have moved inward to 0.315 and 0.685, and 0.20 now lies outside them. Its curvature was positive in both cases, so the sign could not tell us which liquid would gain by splitting. With $\chi=0$ nothing splits. At $\chi=2.5$ the grid finds 0.145 and 0.855. At $x=0.20$ these give a share of $0.055/0.710=0.0775$ in the organic-rich liquid, close to 0.0777. A grid can miss a split. Set $x=0.145$ at $\chi=2.5$ and the script reports “none lower”. Yet 0.145 lies just inside the limit at 0.1448, and a split that puts 0.03% of the molecules in the organic-rich liquid is slightly lower. The proof comes from the shape of the curve. Outside the tangent points it bends upward and joins the tangent smoothly, so [no split can go lower](#theory-4.2.3-p18).

### A measured pair is lopsided

<a id="theory-4.2.3-p17"></a>
Real liquids need not share the model’s symmetry. For 1-butanol and water at 298 K, a critical evaluation of measurements recommends 7.4 g of butanol per 100 g of the water-rich liquid and 20.3 g of water per 100 g of the butanol-rich one [[5]](#hefter "Hefter, in Barton, ed. (1984) · IUPAC Solubility Data Series 15, pp. 33–35, 298 K rows · Recommended mutual solubilities, 7.4 ± 0.1 and 20.3 ± 0.3 g per 100 g solution. The ± is the spread between studies."). We convert these to butanol mole fractions of 0.019 and 0.488. The symmetric model would need them to add up to 1. They add up to 0.507, so no single $\chi$ reproduces both, and our 2.5 does not describe butanol. An equal-mole mixture, unstable in our model, lies just outside the measured gap. A lopsided curve still has a common tangent, but it tilts, so the zero-slope shortcut in [Equation 4.2.3.1](#theory-4.2.3-eq1) fails. [Activity models](activity-theory.md) supply such curves for organic mixtures. The measurements give the coexisting liquids. They do not show how a mixture inside the gap would respond to a nudge. Starting with the masses of water and one organic compound, [compare how BAT and κ describe water activity](activity-theory.md#from-particle-masses-to-activities).

<a id="theory-4.2.4"></a>
## 4.2.4 Metastability, spinodal limits and kinetic arrest

<a id="theory-4.2.4-p1"></a>
We now have two tests, and they need not agree. The tangent points bound the compositions that gain by splitting. The points where the curvature changes sign, the *spinodals*, bound those that fail the nudge test. Between a tangent point and the nearer spinodal the mixed liquid is metastable. It resists small changes although a distant state is lower [[1]](#zuend "Zuend (2022) · §3.4.1, p. 101, Fig. 3.6(b), and p. 102 · Stable, metastable and unstable ranges, with spinodal limits at the inflection points.") [[4]](#carter "Carter (2002) · MIT 3.00, Lecture 32, p. 224, Figs. 32-9 and 32-10 · Positive curvature inside the miscibility gap."). Setting $f''=0$ gives the spinodals [[3]](#noid "Mandalaparthy & Noid (2022) · arXiv v1, p. 43, Eq. 91 · Spinodal of the regular solution, here solved for composition."),

<a id="theory-4.2.4-eq1"></a>
[Equation 4.2.4.1](#theory-4.2.4-eq1)

$$
x_\text{spin}=\frac12\left(1\pm\sqrt{1-\frac{2}{\chi}}\right),\qquad \chi>2 .
$$

| Organic, $x$, at $\chi=2.5$ | Nudge | Best split | Mixed liquid |
| --- | --- | --- | --- |
| Below about 0.145 or above about 0.855 | raises $f$ | none lower | stable |
| Between about 0.145 and 0.276, or 0.724 and 0.855 | raises $f$ | lowers $f$ | metastable |
| Between about 0.276 and 0.724 | lowers $f$ | lowers $f$ | unstable |

<a id="theory-4.2.4-p9"></a>
The table rounds the limits and excludes the boundary points. At a tangent point the second liquid’s share is zero, so splitting gains nothing. At a spinodal the curvature is zero, so its sign cannot decide. The two spinodals exist only for $\chi>2$. At $\chi=2$ the curvature has a single zero, at $x=0.5$, without a change of sign. That liquid is stable, and no composition is unstable.

<details class="theory-proof">
<summary>Show full derivation · Spinodals and the critical point</summary>

<a id="theory-4.2.4-p2"></a>
Set the curvature in [Equation 4.2.2.2](#theory-4.2.2-eq2) to zero. For $\chi\le0$ it is positive at every composition and there is nothing to solve. For $\chi>0$, divide by $2\chi$ and solve the quadratic.

<a id="theory-4.2.4-eq2" tabindex="-1"></a>
[Equation 4.2.4.2](#theory-4.2.4-eq2) · From zero curvature to composition

$$
\begin{aligned}
x(1-x)&=\frac{1}{2\chi}, \\[4pt]
x^2-x+\frac{1}{2\chi}&=0 .
\end{aligned}
$$

<a id="theory-4.2.4-p3"></a>
The roots lie between the pure ends only for $\chi\ge2$. For $0<\chi<2$ they are not real. At $\chi=2$ they merge at $x=0.5$, where the curvature no longer changes sign. The tangent points merge there too, because $m^2$ in [Equation 4.2.3.6](#theory-4.2.3-eq6) shrinks to zero as $\chi$ falls to 2. This is the *critical point*, where the two liquids become identical. For $\chi>2$ the tangent points always lie outside the spinodals, as the [convex-curve argument](#theory-4.2.3-p18) showed.

<a id="theory-4.2.4-p4"></a>
Zero curvature alone does not settle stability. At a spinodal with $\chi>2$ the third derivative is not zero, and an uneven nudge can lower the free energy. Now let $\delta$ take either sign. At $\chi=2.5$ and the lower spinodal, put two thirds of the molecules at $x-\delta$ and one third at $x+2\delta$. With $\delta=0.001$, $\Delta f=-3.7\times10^{-9}$. With $\delta=-0.001$ it is $+3.8\times10^{-9}$. At the critical point the third derivative also vanishes, and the next term decides.

<a id="theory-4.2.4-eq3" tabindex="-1"></a>
[Equation 4.2.4.3](#theory-4.2.4-eq3) · Near the critical composition, at χ = 2

$$
f(x)-f\!\left(\tfrac12\right)\approx\tfrac43\left(x-\tfrac12\right)^4 .
$$

<a id="theory-4.2.4-p5"></a>
The right side is positive on both sides of the center. The liquid at the critical point is stable, but it resists small changes only weakly.

</details>

<a id="theory-4.2.4-p10"></a>
Try both tests on a new case. At $\chi=2.1$ the tangent points are 0.315 and 0.685 and the spinodals are 0.391 and 0.609. What would a liquid at $x=0.35$ do? Its curvature is +0.20, so it resists a nudge. Set `overall` to 0.35 in the script. It gives a change of −0.0002189. Multiplying by $RT$ gives −0.54 J per mole of mixture. It is metastable, as 0.20 was at $\chi=2.5$.

<a id="theory-4.2.4-p6"></a>
The tangent gives the destination. It contains no clock. How does a metastable liquid ever get there? If it starts uniform and nothing seeds it, it needs a large local change in composition, a nucleus of the new liquid. For a small nucleus the surface cost outweighs the gain [[4]](#carter "Carter (2002) · MIT 3.00, Lecture 32, pp. 225 and 228, Eq. 32-18 and Fig. 32-16 · Surface cost against bulk gain for a nucleus. Used here for the mechanism only."). Our 8.92 J per mole is the drop in free energy on complete separation. It is not the height of the barrier, which also depends on the energy of that surface. Between the spinodals even a nudge lowers the bulk free energy, so no nucleation barrier stands in the way. Molecules still have to move. Our curve also leaves out the energy cost of a sharp change in composition, so it cannot predict which small regions grow or what shape a particle takes.

### Waiting for a second liquid

<a id="theory-4.2.4-p7"></a>
Time can matter in real particles. The two experiments below use particles that also contain salt and exchange water with the air, so our two-component $\chi$ does not describe them. Their humidity is given as relative humidity, the [saturation ratio in percent](vapor-pressure.md#theory-4.1.1-p3). One experiment held particles of 2-methylglutaric acid, ammonium sulfate and water, most of them smaller than 1 µm, at 65 ± 3% relative humidity. After 5 minutes, 57 of 101 imaged particles (56%) still looked like one liquid. After 75 minutes, 33 of 137 (24%) did [[6]](#kucinski "Kucinski et al. (2021) · Accepted manuscript, pp. 11–12 and Fig. 3a, p. 13, counts after 5, 20 and 75 minutes for the 2:1 organic-to-salt mixture and their link to nucleation. Pp. 14–16 and Fig. 4, p. 15, proposed shift of the coexistence boundary in submicrometer particles."). Different particles were imaged at each time. The authors attribute the trend to nucleation. A uniform image at 5 minutes was therefore poor evidence that one liquid was the final state. The authors also propose that the coexistence boundary shifts in such small particles, and the smallest stayed uniform. The 24% may still be waiting, or one liquid may be their lowest state. These counts cannot tell which.

<a id="theory-4.2.4-p8"></a>
Slow diffusion is a different obstacle. If molecules barely move, a split can stall whether or not it needs a nucleus. This is *kinetic arrest*. In another experiment, particles of a different organic acid with ammonium bisulfate separated on drying near 38% relative humidity at 263 K and warmer. At 244 K no separation was seen. The authors consider slow diffusion a likely reason, although they did not measure it. Cold alone does not stop a split. With ammonium sulfate, the same organic still separated at 244 K, at 76.0 ± 6.3% relative humidity (95% interval) [[7]](#you "You & Bertram (2015) · Pp. 1359–1360 and Fig. 6, separation humidity of α,4-dihydroxy-3-methoxybenzeneacetic acid with ammonium bisulfate at four temperatures. P. 1358, Table 4, the same organic with ammonium sulfate at 244 K."). Both the salt and the humidity differed, and equilibrium can shift with temperature too. Holding for longer, and approaching the same state from another direction, helps to separate delay from equilibrium.

<a id="theory-4.2.5"></a>
## 4.2.5 Salt hysteresis along a humidity cycle

<a id="theory-4.2.5-p1"></a>
If the past can matter, does a difference between drying and wetting prove that a particle holds two liquids? Replace the organic with a salt and let the air control the water. The amount of salt is now fixed and the water is not. The competing state is also new. It is a crystal, which our liquid model leaves out, so neither $\chi$ nor its spinodals apply.

<a id="theory-4.2.5-p2"></a>
As humidity rises, an ammonium sulfate crystal dissolves into a salt solution at 79.9 ± 0.5% relative humidity at 298 K. This is *deliquescence*. In the terms of [§4.2.1](#theory-4.2.1-p2), the salt then has the same chemical potential in the crystal and in the saturated solution, and the water in that solution is in balance with the vapor. On drying, the solution can persist well below that point, because a crystal must first nucleate. It crystallizes near 35 ± 2%, called *efflorescence* [[8]](#sp "Seinfeld & Pandis (2016) · §10.2, pp. 410–411, Table 10.1 and Fig. 10.5, and §10.2.4, p. 419, Table 10.5 · Deliquescence and efflorescence of ammonium sulfate at 298 K. The balance of chemical potentials is our restatement."). The first humidity follows from equilibrium, here for a flat surface. The second has to be measured, and it can depend on impurities, time and size. In between, humidity alone does not tell you the state.

<a id="theory-4.2.5-p3"></a>
Biskos and colleagues [[9]](#biskos "Biskos et al. (2006) · p. 4634, humidity histories, p. 4639, Fig. 5, and supplement spreadsheet, sheet Fig.5, 20 nm rows at 70% · Mobility-diameter growth factors and the size range tested for both transitions.") brought dry 20 nm ammonium sulfate particles to a nominal 70% relative humidity along two routes. Across the 6–60 nm range they studied, they found no measurable shift in either transition humidity with particle size.

| Humidity route | Diameter ÷ dry diameter | Diameter at 70% (nm) | State the authors infer |
| --- | ---: | ---: | --- |
| 5% → 70% | 0.998 | 19.96 | crystal |
| 5% → 95% → 70% | 1.263 | 25.26 | salt solution |

<a id="theory-4.2.5-p4"></a>
So the answer is no. At the same nominal humidity, the two histories give different states. This dependence on history is *hysteresis*. Yet these particles contain no organic, and the authors infer a crystal and a solution, not two liquids. The instrument measured *electrical mobility diameter*, the size of a sphere with the same charge that would drift equally fast in an electric field. The states are inferred from size and history. The 27% difference between the routes far exceeds the 2.5% sizing accuracy and the 2% agreement of replicate sizes. Relative humidity was uncertain by ±2.5 percentage points [[9]](#biskos "Biskos et al. (2006) · p. 4635, sizing accuracy 2.5% and precision 2%, pp. 4636 and 4639, humidity uncertainty ±2.5% RH, and p. 4639, transition time · Measurement limits."). The instrument allowed 1–2 s for a change of phase, and each route used a separate stream of particles. Finding no shift in the transition humidities does not mean that the curved surface has no effect on the vapor balance. If the wet particles were in equilibrium with vapor at the nominal 70%, the water activity of their solution was below 0.70, as [§4.1](vapor-pressure.md#theory-4.1.3-eq1) explains. Compare [the wetting and drying paths for ammonium sulfate](../measurements/hygroscopic-growth.md#theory-10.19.2-p1).

<a id="theory-4.2.5-p5"></a>
The loop shows that history matters. By itself it does not say why. For this salt, the delay on drying fits a crystal that has yet to nucleate. A metastable liquid mixture or slow water transport could also make two routes disagree. If the difference shrinks with a longer wait, that supports a delay. If it persists, that does not prove equilibrium, because a metastable state can outlast the wait. To claim two liquids, look for two liquids.

### Back to one molecule in five

<a id="theory-4.2.5-p6"></a>
Yes, a liquid can resist every small change and still have a lower free energy as two. In our bulk model at $\chi=2.5$ and $x=0.20$ the curve bends upward, so a nudge fades. Yet this composition lies between the tangent points, where the curve is above the line that joins them. Forming the two coexisting liquids lowers the free energy by 8.92 J per mole of mixture. At 0.50 the liquid fails both tests. At 0.10 it passes both, because it lies outside the tangent points.

> Use the curvature to ask whether a small change lowers the free energy. Use the common tangent to ask whether a split does. If the overall composition lies strictly between its two points of contact, two liquids have lower bulk free energy. Otherwise one liquid is enough. Use time and direct observation to learn whether the split has happened.

<a id="theory-4.2.5-p7"></a>
We fixed the amount of organic in the liquid. In the atmosphere many organic compounds also move between the liquid and the air. If a particle offers them one liquid, or two, how much of each compound will it hold? [Section 4.3](organic-partitioning.md#theory-4.3) takes up that question.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="zuend"></a>
[1] Andreas Zuend (2022). “Thermodynamics, Nonideal Mixing, and Phase Separation.” In David Topping and Michael Bane, eds., *Introduction to Aerosol Modelling: From Theory to Code*, Chapter 3, pp. 78–132. Wiley. [doi:10.1002/9781119625728.ch3](https://doi.org/10.1002/9781119625728.ch3). §3.1.1.2, p. 81, Eq. 3.6, §3.4.1, pp. 97–98 and 101–102, Fig. 3.3(b), p. 96, Fig. 3.6, p. 101, and §3.4.1.4, p. 113, Eq. 3.32. Return to [chemical potential and activity](#theory-4.2.1-p2), [activity above one](#theory-4.2.1-p5), [the lever rule](#theory-4.2.3-p3) or [the three ranges](#theory-4.2.4-p1).

<a id="devoe"></a>
[2] Howard DeVoe (2020). [*Thermodynamics and Chemistry*](https://commons.wikimedia.org/wiki/File:DeVoe,_Howard._%C2%ABThermodynamics_and_Chemistry%C2%BB.pdf), 2nd ed., version 10. §11.1, pp. 305–307 and 310–313, Eqs. 11.1.4, 11.1.8, 11.1.14, 11.1.29–11.1.34 and 11.1.37–11.1.40, and Fig. 11.4. The book calls every composition between the tangent points unstable with respect to separation. We divide that range into metastable and unstable parts. Return to [the regular solution](#theory-4.2.1-p3), [the Gibbs energy of mixing](#theory-4.2.1-p6), [the activity coefficients](#theory-4.2.1-p8), [the common tangent](#theory-4.2.3-p1), [its intercepts](#theory-4.2.3-p6) or [the worked example](#theory-4.2.3-p15).

<a id="noid"></a>
[3] Varun Mandalaparthy and W. G. Noid (2022). “A simple theory for interfacial properties of dilute solutions.” Preprint. [arXiv:2205.05058v1](https://arxiv.org/abs/2205.05058v1). Page 43, Eqs. 87, 90 and 91 of version 1. Return to [the free energy of mixing](#theory-4.2.2-p1), [the coexisting compositions](#theory-4.2.3-p2) or [the spinodals](#theory-4.2.4-p1).

<a id="carter"></a>
[4] W. Craig Carter (2002). [Lecture 32](https://live.ocw.mit.edu/courses/3-00-thermodynamics-of-materials-fall-2002/838bac5a48f13fa9e6a1e449553db80a_lecture_32_oneside.PDF), *Thermodynamics of Materials*, MIT course 3.00, Fall 2002. MIT OpenCourseWare. Pp. 223–225 and 228, Eqs. 32-17 and 32-18, and Figs. 32-7, 32-9, 32-10 and 32-16. Return to [the nudge test](#theory-4.2.2-p3), [metastability](#theory-4.2.4-p1) or [the nucleus](#theory-4.2.4-p6).

<a id="hefter"></a>
[5] G. T. Hefter (1984). Critical evaluation of 1-butanol with water, dated November 1982. In A. F. M. Barton, ed., [*Alcohols with Water*](https://srdata.nist.gov/solubility/IUPAC/SDS-15/SDS-15.pdf), IUPAC Solubility Data Series 15, pp. 33–35. Pergamon Press. Mole fractions are our conversion, with molar masses of 74.123 and 18.015 g mol⁻¹. [Return to the measured pair](#theory-4.2.3-p17).

<a id="kucinski"></a>
[6] Theresa M. Kucinski, Emily-Jean E. Ott and Miriam Arak Freedman (2021). “Dynamics of liquid–liquid phase separation in submicrometer aerosol.” *Journal of Physical Chemistry A* 125, 4446–4453. [doi:10.1021/acs.jpca.1c01985](https://doi.org/10.1021/acs.jpca.1c01985). Page numbers refer to the [accepted manuscript](https://www.osti.gov/servlets/purl/1836818), pp. 11–12 and 14–16, Fig. 3a, p. 13, and Fig. 4, p. 15. [Return to the timed experiment](#theory-4.2.4-p7).

<a id="you"></a>
[7] Y. You and A. K. Bertram (2015). “Effects of molecular weight and temperature on liquid–liquid phase separation in particles containing organic species and inorganic salts.” *Atmospheric Chemistry and Physics* 15, 1351–1365. [doi:10.5194/acp-15-1351-2015](https://doi.org/10.5194/acp-15-1351-2015). P. 1358, Table 4, and pp. 1359–1360, Fig. 6. [Return to the cold particles](#theory-4.2.4-p8).

<a id="sp"></a>
[8] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §10.2, pp. 410–411, Table 10.1 and Fig. 10.5, and §10.2.4, p. 419, Table 10.5. [Return to the salt’s two humidities](#theory-4.2.5-p2).

<a id="biskos"></a>
[9] G. Biskos, D. Paulsen, L. M. Russell, P. R. Buseck and S. T. Martin (2006). “Prompt deliquescence and efflorescence of aerosol nanoparticles.” *Atmospheric Chemistry and Physics* 6, 4633–4642. [doi:10.5194/acp-6-4633-2006](https://doi.org/10.5194/acp-6-4633-2006). Pp. 4634–4636 and 4639, Fig. 5, with values from the supplement. Return to [the two routes](#theory-4.2.5-p3) or [the measurement limits](#theory-4.2.5-p4).

---
theorySection: true
theorySymbols:
  φ: local-liquid-volume-ratio@theory-2.5.1-p1
  r: radius@theory-2.5.1-p1
  H: local-henry-constant@theory-2.5.1-p3
  p: local-partial-pressure@theory-2.5.1-p3
  R: local-molar-gas-constant@theory-2.5.1-p4
  T: local-temperature@theory-2.5.1-p4
  ξ: local-dissolved-share@theory-2.5.1-p4
  K: local-acid-constant@theory-2.5.2-p4
  k: local-rate-coefficient@theory-2.5.3-p7
  ν: local-loss-frequency-in-drop@theory-2.5.3-p5
  S: local-total-sulfur-dioxide@theory-2.5.3-p17
  P: local-total-hydrogen-peroxide@theory-2.5.3-p17
  a: local-peroxide-path-coefficient@theory-2.5.3-p17
  Δ: local-supply-difference@theory-2.5.3-p17
  t: local-elapsed-time@theory-2.5.3-p17
  δ: local-reaction-depth@theory-2.5.4-p2
  ω: local-ozone-loss-frequency-in-drop@theory-2.5.4-p2
  κ: local-molecular-diffusivity@theory-2.5.4-p2
  η: local-share-of-mixed-rate@theory-2.5.4-p4
  c: local-concentration@theory-2.5.4-p11
  α: local-entry-probability@theory-2.5.4-p11
  v: local-mean-molecular-speed@theory-2.5.4-p11
  x: local-distance-from-center@theory-2.5.4-p14
  q: local-ozone-in-water@theory-2.5.4-p14
  γ: local-net-uptake-probability@theory-2.5.4-p16
  Z: local-fixed-net-charge@theory-2.5.4-p24
description: Follow SO₂ into cloud drops and find how a cloud that holds almost none of it in its water can still turn much of it into sulfate, and what sets the pace.
---

# 2.5 Aqueous chemistry and mass-transfer limits

<a id="theory-2.5"></a>
<a id="theory-2.5-fig1"></a>
![Two panels show the same cloud drop and the same 270 sulfur dots. Now, 1 dot is SO₂ dissolved in the drop and 269 are SO₂ in the gas. Thirty minutes later, 103 dots, or 38%, are sulfate in the drop, 1 is still dissolved SO₂ and 166 are SO₂ in the gas. In both panels an arrow leads from the gas into the drop, because SO₂ keeps entering as the dissolved part reacts.](../../images/aqueous-chemistry/toc.svg)

<a id="theory-2.5-p1"></a>
In [§2.4](oxidation-precursors.md#theory-2.4.3-p4), sulfur dioxide (SO₂) lasted 8 days against the hydroxyl radical (OH), and two thirds of it reached the ground first. Now send the same gas through a cloud. Our cloud is a synthetic parcel of air with 2.0 parts per billion (ppb) of SO₂, some hydrogen peroxide (H₂O₂), some ozone (O₃) and small, mildly acid drops. At any moment only about **1 SO₂ molecule in 270** is dissolved in the drops. The rest is gas. Thirty minutes later, **38%** of the SO₂ has become sulfate, the ion SO₄²⁻. In clear air, OH would have converted about 0.3% in the same time. If almost none of the SO₂ is in the water at any moment, how can the cloud convert so much of it?

## Knowledge graph

<a id="theory-2.5-fig2"></a>
![Knowledge map. In the center, 270 dots stand for the same SO₂ in a cloud of mildly acid drops, drop A. Now one dot, 0.37%, is dissolved. Thirty minutes later 38% are sulfate in the drop, because what reacts is refilled from the air. Above left, liquid water and solubility set how much dissolves, which feeds the reaction. Above right, a pH scale marks drop A at 4.5 and drop B at 6.0. Higher pH holds more SO₂. It also slows the H₂O₂ step and speeds ozone. Below right, the oxidant sets the pace. The H₂O₂ path is steady from A to B but runs short of peroxide, while the ozone path is over 100 times faster in B. Below left, ozone reaches the middle of drop A but only a thin skin of drop B. Fast loss thins that skin, and big drops slow the ozone path. A heavy arrow from the center back to pH shows that sulfate adds acid. Without a buffer, drop B falls to pH 3.7.](../../images/aqueous-chemistry/graph.svg)

<a id="theory-2.5-p2"></a>
Start in the center, with the same SO₂ counted twice. Few molecules are dissolved at any moment, but those few react within seconds, and others take their place from the air. The dissolved share is like a doorway. Counting the people in it does not tell you how many have walked through. The pace depends on which *oxidant* the dissolved sulfur meets. Here that means the molecule, H₂O₂ or O₃, that turns it into sulfate.

<a id="theory-2.5-p3"></a>
Follow the two arrows from the pH scale. A and B differ only in pH. At higher pH the water holds more sulfur, but each dissolved sulfur atom reacts more slowly with H₂O₂. The effects nearly cancel. With O₃ they reinforce each other. More sulfur dissolves and it reacts faster. At the bottom left you can see the cost. O₃ reacts so quickly in B that it reaches only a thin layer of water. As the drop grows, that layer takes up less of its volume.

<a id="theory-2.5-p4"></a>
The heavy arrow is the return. Sulfate brings acid, so the product changes the drop that made it. A *buffer* is something in the water that soaks up new acid. Without one, B slides to pH 3.7. All of this begins at the top left. How much gas can so little water hold?

<a id="theory-2.5.1"></a>
## 2.5.1 Gas dissolution and liquid water content

<a id="theory-2.5.1-p1"></a>
A cloud is almost all air. The mass of liquid water in each cubic meter of air is its *liquid water content*. Observed values run from about 0.05 to 3 g m⁻³, most of them between 0.1 and 0.3 [[1]](#sp "Seinfeld & Pandis (2016) · §7.1, pp. 266–267, Eq. 7.1 · Range of cloud liquid water content and its conversion to a volume ratio."). Ours is 0.30 g m⁻³. One gram of water fills 1 cm³, so this is 0.30 cm³ of water in a cubic meter of air. As a ratio of volumes, water to air, it is $\varphi=3.0\times10^{-7}$. We put all of it into equal drops of radius $r_\text{d}=10$ µm.

<a id="theory-2.5.1-p2"></a>
Follow one SO₂ molecule. It strikes a drop, enters the water, wanders and may leave again. After a while arrivals and departures balance. If the solution is dilute, the balance is simple. Twice the gas pressure gives twice the concentration in the water. This is *Henry’s law* [[1]](#sp "Seinfeld & Pandis (2016) · §7.2, p. 268, Eq. 7.3 · Henry’s law for a dilute solution and the warning about the inverse convention.").

<a id="theory-2.5.1-eq1"></a>
[Equation 2.5.1.1](#theory-2.5.1-eq1) · Concentration in the water

$$
[\text{X}]=H\,p_\text{X} .
$$

<a id="theory-2.5.1-p3"></a>
Here $[\text{X}]$ is the concentration of gas X in the water, in moles per liter of water. Its [partial pressure](../thermodynamics/air-composition.md#theory-1.1.3-p1) in the air is $p_\text{X}$, in atm. At a total pressure of 1 atm, 1 ppb is 10⁻⁹ atm. The *Henry’s law constant* $H$ is in mol L⁻¹ atm⁻¹, and a larger $H$ means a more soluble gas. Some books use the inverse, so check the units before you borrow a value.

<a id="theory-2.5.1-p4"></a>
What share of all the X is in the water? Compare the two amounts in the same volume of air [[9]](#wh "Wallace & Hobbs (2006) · pp. 260–262, Eqs. 6.42–6.44 · Liquid water content converts a dissolved concentration to an amount per volume of air."). One mole of gas at 1 atm fills 24.47 L, because $RT=24.47$ L atm mol⁻¹ at our temperature $T=298.15$ K, where $R$ is the gas constant. Each liter of air therefore holds $p_\text{X}/RT$ moles as gas and $\varphi Hp_\text{X}$ moles in its water. The ratio of water to gas is $HRT\varphi$, and the pressure cancels. The *dissolved share* $\xi$ follows [[1]](#sp "Seinfeld & Pandis (2016) · p. 270, Eqs. 7.6–7.9 · Ratio of dissolved to gaseous amount and the dissolved fraction.").

<a id="theory-2.5.1-eq2"></a>
[Equation 2.5.1.2](#theory-2.5.1-eq2) · Share of a gas that is in the water

$$
\xi=\frac{HRT\varphi}{1+HRT\varphi} .
$$

| Gas | $H$ (mol L⁻¹ atm⁻¹) | Dissolved, per million molecules |
| --- | ---: | ---: |
| SO₂, by Henry’s law alone | 1.23 | 9 |
| H₂O₂ | 100,000 | 420,000 |
| O₃ | 0.011 | 0.08 |

<a id="theory-2.5.1-p5"></a>
These constants are textbook values for 298 K [[1]](#sp "Seinfeld & Pandis (2016) · p. 269, Table 7.2 · Henry’s law constants of SO₂, H₂O₂ and O₃ at 298 K."). The dissolved share depends on the gas and on how much water there is. It does not depend on how much gas there is, or on the size of the drops. H₂O₂ is so soluble that 42% of it is in the water. A newer recommended $H$, about 13% lower, would make that 39% [[2]](#sander "Sander (2023) · p. 10914 · Evaluated Henry’s law constant of H₂O₂ from Burkholder et al. (2019), converted to mol per liter per atm.").

<a id="theory-2.5.1-p6"></a>
Our parcel is *closed*, so nothing enters or leaves it. Its 2.0 ppb of SO₂, 1.0 ppb of H₂O₂ and 40 ppb of O₃ are totals, gas plus dissolved. Of the 1.0 ppb of H₂O₂, 0.42 goes into the drops and 0.58 stays in the gas. By the same rule 9 SO₂ molecules in a million should be dissolved. Our drops hold about 400 times as much sulfur as that. Where does the extra room come from?

<a id="theory-2.5.2"></a>
## 2.5.2 Acid–base speciation

<a id="theory-2.5.2-p1"></a>
In water, SO₂ does not stay whole. It joins a water molecule and gives up a hydrogen ion, H⁺. Then it can give up a second one [[9]](#wh "Wallace & Hobbs (2006) · p. 261, Eq. 6.45 · Dissolved sulfur dioxide forms bisulfite and sulfite in water.") [[1]](#sp "Seinfeld & Pandis (2016) · p. 272, Table 7.4, and pp. 275–276, Eqs. 7.40–7.42 · The two ionization steps of dissolved SO₂, their constants and the effective Henry’s law constant.").

<a id="theory-2.5.2-eq1"></a>
[Equation 2.5.2.1](#theory-2.5.2-eq1) · Dissolved SO₂ splits twice

$$
\begin{aligned}
\text{SO}_2+\text{H}_2\text{O}&\rightleftharpoons\text{HSO}_3^-+\text{H}^+,\\
\text{HSO}_3^-&\rightleftharpoons\text{SO}_3^{2-}+\text{H}^+ .
\end{aligned}
$$

<a id="theory-2.5.2-p2"></a>
The ions are *bisulfite*, HSO₃⁻, and *sulfite*, SO₃²⁻. Henry’s law ties the gas only to the dissolved SO₂ that is still whole. When a molecule splits, it leaves that balance and another can come in from the gas. So the water holds whole SO₂ and, on top of it, all the ions. We call all three forms S(IV) because sulfur has the same oxidation state, +4, in each. Splitting off H⁺ leaves that number unchanged. Oxidation to sulfate raises it to +6, written S(VI). The splitting takes less than a thousandth of a second in drops like ours, so the three forms stay in balance with one another [[1]](#sp "Seinfeld & Pandis (2016) · p. 510, Eq. 12.71 and text · Ionization times of dissolved SO₂ and bisulfite.").

<a id="theory-2.5.2-p3"></a>
How many molecules split depends on the acid already in the water. Write $[\text{H}^+]$ for the concentration of hydrogen ions in mol L⁻¹. Then pH is $-\log_{10}[\text{H}^+]$, so one unit of pH is a factor of ten [[1]](#sp "Seinfeld & Pandis (2016) · p. 272, Eq. 7.13 · Definition of pH from the hydrogen ion concentration."). Strictly, pH uses the [activity](../thermodynamics/vapor-pressure.md#theory-4.1.2-p1) of H⁺, its effective concentration, which is nearly the same in dilute cloud water. The drops in our cloud, which we now call **drop A**, have pH 4.5, or $3.16\times10^{-5}$ mol L⁻¹ of H⁺. We hold that value fixed for now, as a strong buffer would, and later take the buffer away.

<a id="theory-2.5.2-p4"></a>
Each splitting has an *acid constant*, $K_1=1.3\times10^{-2}$ and $K_2=6.6\times10^{-8}$ mol L⁻¹. Divide $K_1$ by $[\text{H}^+]$ and you get the number of bisulfite ions for each whole SO₂. In drop A that is 0.013 divided by 0.0000316, or 411. That is the missing factor of 400. Counting all three forms, the gas behaves as if its Henry’s law constant were larger.

<a id="theory-2.5.2-eq2"></a>
[Equation 2.5.2.2](#theory-2.5.2-eq2) · Effective Henry’s law constant of SO₂

$$
\begin{aligned}
H_\text{eff}&=H\biggl(1+\frac{K_1}{[\text{H}^+]}\\
&\qquad+\frac{K_1K_2}{[\text{H}^+]^2}\biggr) .
\end{aligned}
$$

<a id="theory-2.5.2-p5"></a>
Put $H_\text{eff}$ in place of $H$ in [Equation 2.5.1.2](#theory-2.5.1-eq2). In drop A it is 508 mol L⁻¹ atm⁻¹, and the dissolved share is 0.37%, or 1 in 270. That is the number from the opening.

<a id="theory-2.5.2-p6"></a>
Now change one thing. **Drop B** sits in the same air with the same water and the same radius, but its pH is held at 6.0. Less H⁺ means more splitting. Measured cloud and fog water mostly falls between pH 3 and 6 [[3]](#pye "Pye et al. (2020) · §7.2.2, p. 4851 · Typical measured pH of cloud and fog water."), so B is at the upper edge of what is common. When we say that A or B makes sulfate, we mean a whole cloud of such drops.

| Dissolved sulfur | Drop A, pH 4.5 | Drop B, pH 6.0 |
| --- | ---: | ---: |
| Whole SO₂, share of S(IV) | 0.24% | 0.007% |
| Bisulfite, share of S(IV) | 99.6% | 93.8% |
| Sulfite, share of S(IV) | 0.21% | 6.2% |
| $H_\text{eff}$ (mol L⁻¹ atm⁻¹) | 508 | 17,000 |
| Dissolved share of all SO₂, $\xi$ | 0.37% | 11.1% |
| S(IV) in the water (µmol L⁻¹) | 1.0 | 30 |

<a id="theory-2.5.2-p7"></a>
So “almost all the SO₂ is still gas” fits drop A, but not every cloud. Cool drop B to 278 K and 29% would be dissolved, because these gases dissolve better in cold water. H₂O₂ and O₃ hardly split at these pH values, so their solubility is the same in A and B [[1]](#sp "Seinfeld & Pandis (2016) · pp. 281–282 · Negligible ionization of H₂O₂ below pH 7.5, and the solubility of O₃.").

<details class="theory-proof">
<summary>Show full derivation · Dissolved share and ionization (Equations 2.5.2.3 and 2.5.2.4)</summary>

<a id="theory-2.5.2-p8"></a>
Take one liter of air. We assume an ideal gas, a dilute solution and enough time for balance. Each acid constant is the balance of its own splitting, with concentrations in mol L⁻¹. Solve each for the ion it makes, starting from the whole SO₂ that Henry’s law allows.

<a id="theory-2.5.2-eq3" tabindex="-1"></a>
[Equation 2.5.2.3](#theory-2.5.2-eq3) · From gas pressure to three forms

$$
\begin{aligned}
{[\text{SO}_2]}&=H\,p,\\[4pt]
[\text{HSO}_3^-]&=\frac{K_1[\text{SO}_2]}{[\text{H}^+]},\\[4pt]
[\text{SO}_3^{2-}]&=\frac{K_2[\text{HSO}_3^-]}{[\text{H}^+]} .
\end{aligned}
$$

<a id="theory-2.5.2-p9"></a>
Add the three lines and factor out $Hp$. The rest is the bracket in [Equation 2.5.2.2](#theory-2.5.2-eq2). For the share, divide the amount in the water by the amount in water and gas together.

<a id="theory-2.5.2-eq4" tabindex="-1"></a>
[Equation 2.5.2.4](#theory-2.5.2-eq4) · The pressure cancels

$$
\begin{aligned}
\xi&=\frac{\varphi H_\text{eff}\,p}{\varphi H_\text{eff}\,p+p/RT}\\[4pt]
&=\frac{H_\text{eff}RT\varphi}{1+H_\text{eff}RT\varphi} .
\end{aligned}
$$

<a id="theory-2.5.2-p10"></a>
The units agree, since $H$ is in mol L⁻¹ atm⁻¹, $RT$ is in L atm mol⁻¹ and $\varphi$ is a pure ratio. When $HRT\varphi$ is small, the share is proportional to the water. When it is large, the share approaches one. Half the gas is dissolved when $H=1/(RT\varphi)$, which is $1.4\times10^5$ mol L⁻¹ atm⁻¹ in our cloud. H₂O₂ is just below that. For drop A, 508 × 24.47 × 3.0 × 10⁻⁷ = 0.00373, and dividing by 1.00373 gives 0.37%. An independent set of constants for SO₂ moves the shares only from 0.37% to 0.40% in A and from 11.1% to 11.9% in B [[4]](#goldberg "Goldberg & Parker (1985) · p. 353, Table 9 · Recommended Gibbs energies for SO₂ dissolving and ionizing at 298.15 K. The constants and shares are our calculation.").

</details>

<a id="theory-2.5.2-p11"></a>
B holds 30 times as much dissolved sulfur as A. Does it lose SO₂ 30 times as fast?

<a id="theory-2.5.3"></a>
## 2.5.3 Aqueous reactions and transport resistance

<a id="theory-2.5.3-p1"></a>
Two oxidants wait in the water. Each turns one S(IV) into one sulfate. We write the reactions from SO₂, so that every atom counts.

<a id="theory-2.5.3-eq1"></a>
[Equation 2.5.3.1](#theory-2.5.3-eq1) · Two ways to make sulfate

$$
\begin{aligned}
&\text{SO}_2+\text{H}_2\text{O}_2\\
&\quad\rightarrow\text{SO}_4^{2-}+2\,\text{H}^+,\\[4pt]
&\text{SO}_2+\text{O}_3+\text{H}_2\text{O}\\
&\quad\rightarrow\text{SO}_4^{2-}+2\,\text{H}^++\text{O}_2 .
\end{aligned}
$$

<a id="theory-2.5.3-p2"></a>
One SO₂ uses up one H₂O₂ or one O₃. Each sulfate also brings two H⁺, which will matter once the buffer is gone.

### How does a rate in water become a loss in air?

<a id="theory-2.5.3-p3"></a>
Chemists measure these reactions per liter of water. We want the loss of SO₂ per volume of air. Work it out once in numbers, for H₂O₂ in drop A. Multiply the effective Henry’s law constant by the partial pressure of the SO₂ left in the gas (99.63% of 2.0 ppb). Using unrounded values gives 1.012 µmol L⁻¹ of S(IV). Each dissolved S(IV) reacts with a frequency of 0.136 s⁻¹, for reasons we will see in a moment, so on average it lasts about 7 s. Each cubic meter of air holds $3.0\times10^{-4}$ L of water.

<a id="theory-2.5.3-eq2"></a>
[Equation 2.5.3.2](#theory-2.5.3-eq2) · Loss per second, in µmol per liter of water and then per cubic meter of air

$$
\begin{aligned}
\text{water}&=1.012\times0.136\\
&=0.138,\\[4pt]
\text{air}&=0.138\times3.0\times10^{-4}\\
&=4.1\times10^{-5} .
\end{aligned}
$$

<a id="theory-2.5.3-p4"></a>
The two rates are 0.138 µmol per liter of water per second and 4.1 × 10⁻⁵ µmol per cubic meter of air per second. The second looks tiny, but so is the supply. The 2.0 ppb of SO₂ is only [0.082 µmol per cubic meter of air](../thermodynamics/air-composition.md#theory-1.1.3-eq1). Divide this amount by the loss per second and you get about 2,000 s, or **33 min**. Against OH it was 8 days, about 350 times as long. The cloud keeps that lead only while the air stays inside it and H₂O₂ remains.

<a id="theory-2.5.3-p5"></a>
There is a shorter way. Let $\nu$ be the *loss frequency* inside the drop, the fraction of the dissolved S(IV) that reacts each second. Only the dissolved share $\xi$ can react. So of all the SO₂, gas and dissolved together, the fraction lost each second is

<a id="theory-2.5.3-eq3"></a>
[Equation 2.5.3.3](#theory-2.5.3-eq3) · Loss frequency of all the SO₂

$$
\text{loss frequency}=\xi\,\nu .
$$

<a id="theory-2.5.3-p6"></a>
Its inverse is the [lifetime](../thermodynamics/residence-times.md#theory-1.2.3-p1). In drop A, 7.3 s divided by 0.0037 is again 33 min. That answers the opening. The dissolved share is small, but it reacts within seconds and is replaced. Sealed off from the air, drop A would run out of S(IV) after making about 0.007 ppb of sulfate. From here on, *lifetime* means that of all the SO₂, gas plus dissolved. When we time only the molecules in the water, we say so. The rule holds as long as the gas refills the water faster than the reaction empties it, which we test below.

### Does more dissolved sulfur react faster?

<a id="theory-2.5.3-p7"></a>
What sets $\nu$? H₂O₂ attacks bisulfite, and H⁺ helps it do so. O₃ attacks all three forms, but at very different speeds [[1]](#sp "Seinfeld & Pandis (2016) · p. 286, Eq. 7.80, and p. 289, Eq. 7.84 · Rate laws and 298 K coefficients for S(IV) with O₃ and with H₂O₂."). Each reaction has a measured [*rate coefficient*](reaction-kinetics.md#theory-2.1.1) $k$.

<a id="theory-2.5.3-eq4"></a>
[Equation 2.5.3.4](#theory-2.5.3-eq4) · Loss frequency of dissolved S(IV) to each oxidant

$$
\begin{aligned}
\nu_{\text{H}_2\text{O}_2}&=k_{\text{H}_2\text{O}_2}[\text{H}^+][\text{H}_2\text{O}_2]\\
&\quad\times(\text{bisulfite share}),\\[4pt]
\nu_{\text{O}_3}&=k_{\text{O}_3}[\text{O}_3] .
\end{aligned}
$$

<a id="theory-2.5.3-p8"></a>
Take H₂O₂ first, with $k_{\text{H}_2\text{O}_2}=7.5\times10^7$ L² mol⁻² s⁻¹. By Henry’s law, the 0.577 ppb of H₂O₂ in the gas keeps $5.77\times10^{-5}$ mol L⁻¹ in the water. In drop A, the product of $7.5\times10^7$, $3.16\times10^{-5}$, $5.77\times10^{-5}$ and the bisulfite share, 0.996, is the 0.136 s⁻¹ we used above. (The full rate law also divides by $1+13[\text{H}^+]$, which matters only below about pH 2.)

<a id="theory-2.5.3-p9"></a>
Now go from A to B. The dissolved share rises 30 times. But H⁺ falls 32 times and the bisulfite share falls a little too, so each dissolved S(IV) reacts 34 times more slowly. The two nearly cancel. The lifetime of the SO₂ changes only from 33 to 37 min.

<a id="theory-2.5.3-p10"></a>
O₃ reacts with whole SO₂, bisulfite and sulfite at rates set by coefficients of $2.4\times10^4$, $3.7\times10^5$ and $1.5\times10^9$ L mol⁻¹ s⁻¹, respectively. Weight each coefficient by its share of S(IV) and add. The average $k_{\text{O}_3}$ is $3.48\times10^6$ in A and $9.32\times10^7$ L mol⁻¹ s⁻¹ in B. Both drops start with $4.4\times10^{-10}$ mol L⁻¹ of O₃ at the surface (0.011 times 40 billionths of an atmosphere). If that concentration held throughout each drop, B’s 27-fold increase in the average coefficient and 30-fold increase in dissolved share would make it about 800 times as fast.

| At the start, with every drop well mixed | Drop A | Drop B |
| --- | ---: | ---: |
| Dissolved share $\xi$ | 0.37% | 11.1% |
| One S(IV) in the water lasts, against H₂O₂ | 7.3 s | 4.1 min |
| All the SO₂ lasts, against H₂O₂ | 33 min | 37 min |
| One S(IV) in the water lasts, against O₃ | 11 min | 24 s |
| All the SO₂ lasts, against O₃ | 49 h | 3.7 min |

<a id="theory-2.5.3-fig1"></a>
![Line plot of the loss frequency of SO₂ per hour, on a log axis with matching lifetimes on the right, against the pH of cloud drops from 3 to 6.5. The line for H₂O₂ is nearly flat, with drop A at 33 minutes (pH 4.5) and drop B at 37 minutes (pH 6). The lines for O₃ start far below it and rise steeply. In drop A the lifetime to O₃ is 50 hours. In drop B it is 3.7 minutes on the dashed line for a mixed drop, but 22 minutes on the solid line that includes diffusion into a drop of 10 µm radius. A band around the solid line covers radii of 3 to 30 µm. OH in clear air is a low flat line at 8 days.](../../images/aqueous-chemistry/response.svg)

[**Figure 2.5.3.1.**](#theory-2.5.3-fig1) How fast the synthetic cloud removes SO₂ at the start, for drops held at each pH. Circles mark drop A and squares drop B. The dashed line lets O₃ mix through the whole drop. The solid O₃ line includes diffusion into drops of 10 µm radius, and the band runs from 3 µm (upper edge) to 30 µm (lower edge). At A diffusion changes little, from 49 to 50 h. At B the open square is O₃ in a mixed drop, the upper filled square is O₃ with diffusion (22 min) and the lower one is H₂O₂ (37 min). All lines count the gas and the dissolved SO₂ and use our totals, 0.30 g m⁻³ of water and 298.15 K.

<a id="theory-2.5.3-p11"></a>
The H₂O₂ line is almost level, which is the cancellation. The dashed O₃ line climbs across it at pH 5.5. That crossing belongs to our amounts, and more O₃ or less H₂O₂ would move it to lower pH. We will come back to the solid line that bends away.

### What stops the conversion?

<a id="theory-2.5.3-p12"></a>
Lifetimes describe the start. Then the supplies run down. In drop A nearly every new sulfate costs one H₂O₂, and the parcel has half as much H₂O₂ as SO₂. After 30 min the cloud has made **0.76 ppb** of sulfate. That is 38% of the SO₂. O₃ made only 0.015 ppb of it. If the first loss frequency had lasted, the total would be 1.20 ppb. But only 0.25 ppb of H₂O₂ is left, so the reaction has slowed. However long the cloud lasts, the H₂O₂ path can never make more than the 1.0 ppb it started with.

<a id="theory-2.5.3-p13"></a>
What if the cloud is cold? At 278 K each reaction is slower, but SO₂ and H₂O₂ dissolve so much better that A makes more, 0.96 ppb [[1]](#sp "Seinfeld & Pandis (2016) · p. 269, Table 7.3, p. 295, p. 301, Table 7A.1, and p. 304, Table 7A.7 · Temperature dependence of solubility, ionization and rates, and why colder drops can react faster. The amount is our calculation.").

<details class="theory-proof">
<summary>Show full derivation · Why acid cancels, and the closed budget (Equations 2.5.3.5 to 2.5.3.7)</summary>

<a id="theory-2.5.3-p14"></a>
Start with the cancellation. The H₂O₂ path needs the product of $\xi$, the bisulfite share and $[\text{H}^+]$. From [Equation 2.5.2.3](#theory-2.5.2-eq3), the bisulfite share is $HK_1/(H_\text{eff}[\text{H}^+])$. From [Equation 2.5.2.4](#theory-2.5.2-eq4), $\xi=(1-\xi)H_\text{eff}RT\varphi$. Multiply.

<a id="theory-2.5.3-eq5" tabindex="-1"></a>
[Equation 2.5.3.5](#theory-2.5.3-eq5) · Both H⁺ and the effective constant drop out

$$
\begin{aligned}
&\xi\times(\text{bisulfite share})\times[\text{H}^+]\\
&\quad=(1-\xi)\,HK_1RT\varphi .
\end{aligned}
$$

<a id="theory-2.5.3-p15"></a>
Only $1-\xi$ still depends on pH. It is 0.996 in A and 0.889 in B, which is the 11% drop in loss frequency that takes 33 min to 37. The divisor $1+13[\text{H}^+]$ in the full rate law is 1.0004 in A.

<a id="theory-2.5.3-p16"></a>
Now the budget. Assume the pH, water and temperature stay fixed, nothing enters or leaves, and leave out O₃.

<a id="theory-2.5.3-p17"></a>
Let $S$ and $P$ be the totals of SO₂ and H₂O₂ in ppb, with starting values $S_0$ and $P_0$, and let $t$ be the time in seconds. Both fall at the same rate, $aSP$. The coefficient $a$ is the loss frequency of SO₂ per ppb of H₂O₂, which is $5.06\times10^{-4}$ ppb⁻¹ s⁻¹ in A. The difference $\Delta=S-P$ therefore never changes. Put $P=S-\Delta$ into the balance.

<a id="theory-2.5.3-eq6" tabindex="-1"></a>
[Equation 2.5.3.6](#theory-2.5.3-eq6) · One equation is left

$$
\begin{aligned}
\frac{dS}{dt}&=-aSP,\\[4pt]
\frac{dP}{dt}&=-aSP,\\[4pt]
\frac{dS}{dt}&=-aS(S-\Delta) .
\end{aligned}
$$

<a id="theory-2.5.3-p18"></a>
For unequal starting amounts, separate the variables and split the fraction $1/[S(S-\Delta)]$ in two. Integrating from the start gives

<a id="theory-2.5.3-eq7" tabindex="-1"></a>
[Equation 2.5.3.7](#theory-2.5.3-eq7) · SO₂ left after a time $t$

$$
S=\frac{\Delta\,S_0}{S_0-P_0\,e^{-a\Delta t}} .
$$

<a id="theory-2.5.3-p19"></a>
With $\Delta=1.0$ ppb and $t=1800$ s the exponential is 0.402, so $S=2/1.598=1.25$ ppb. The sulfate made is 0.75 ppb, and O₃ brings it to 0.76. At $t=0$ the formula returns $S_0$. Here SO₂ starts in excess, so $S$ approaches $\Delta$ as H₂O₂ runs out. If H₂O₂ starts in excess, $S$ approaches zero. For equal amounts the formula gives zero divided by zero. Instead integrate $dS/dt=-aS^2$ to get $S=S_0/(1+aS_0t)$. In all three cases the smaller supply sets the ceiling.

</details>

### Does a real cloud do this?

<a id="theory-2.5.3-p20"></a>
Aircraft and a ship sampled low clouds over the ocean west of South America. The cloud water had pH 4.2, there was about 0.2 g m⁻³ of it, and dissolved S(IV) was barely detectable [[5]](#yang "Yang et al. (2011) · p. 5088 · Cloud water pH, liquid water and dissolved S(IV) in stratocumulus of the southeastern Pacific."). Yet oxidation in cloud was the largest sink of SO₂. To balance their budget, the authors needed about ten times the loss to OH [[5]](#yang "Yang et al. (2011) · Conclusions, p. 5094 · Loss in cloud needed to close the SO₂ budget, beside the loss to OH."). Little sulfur in the water went with a large loss, though the air held only about 25 parts per trillion of SO₂.

<a id="theory-2.5.3-p21"></a>
That loss was inferred by closing a budget, not timed inside a cloud. Those clouds also had far more H₂O₂ than SO₂, the opposite of our parcel. The authors judged our laboratory rate for H₂O₂ too fast for their budget. By their estimate it is three times another published rate [[5]](#yang "Yang et al. (2011) · pp. 5088–5089 · Comparison of two laboratory rates for S(IV) with H₂O₂ at 282 K against the SO₂ budget.").

<a id="theory-2.5.3-p22"></a>
The textbook that lists our rate finds that published rates agree within error [[1]](#sp "Seinfeld & Pandis (2016) · p. 289, Fig. 7.17 · Agreement of published rates for S(IV) with H₂O₂."). Ammann and colleagues prefer the slower Martin and Damschen rate at 283 K [[6]](#ammann "Ammann et al. (2013) · p. 8097, sheet VI.A1.19 · Preferred rate coefficient at 283 K. The ratio and sensitivity are our calculations."). At that temperature our textbook rate is about 1.6 times as fast. If the same ratio held at 298 K, drop A would convert 31% instead of 38% in 30 min. At a third of our rate it would convert 22%. So our 33 min describes a synthetic parcel, not those clouds.

### Can the gas keep up?

<a id="theory-2.5.3-p23"></a>
We assumed that the water refills at once. Return to our one SO₂ molecule, in the cloud of A drops, and time its trips. It must diffuse through the air to a drop and then cross the surface. The chance that a molecule enters when it strikes is its *entry probability*, also called the mass accommodation coefficient. For SO₂ on water an evaluation gives 0.11 [[6]](#ammann "Ammann et al. (2013) · p. 8097, sheet VI.A1.19 · Evaluated bulk accommodation coefficient of SO₂ on water, 268 to 298 K."). With that value the molecule spends about 12 s in the gas before a drop takes it up ([derivation](#theory-2.5.4-eq4)). It then stays in the water for about 0.05 s. Reaction there takes about 7 s, so it usually leaves unchanged.

<a id="theory-2.5.3-p24"></a>
About one visit in 160 ends as sulfate, so SO₂ keeps swapping between air and water and the balance holds. The 12 s trip adds under 1% to the 33 min, so chemistry sets the pace. Most of the trip is diffusion through the air, so H₂O₂ also needs about 12 s. For these 10 µm drops, a much lower entry probability could make the trip matter. With an entry probability of 1 in 10,000, it would take 24 min.

<a id="theory-2.5.3-p25"></a>
So supply from the air is not the problem for SO₂. In drop B, though, sulfite destroys O₃ quickly. Can O₃ reach the middle of the drop before it reacts?

<a id="theory-2.5.4"></a>
## 2.5.4 Reactions at the interface and transport into the bulk

<a id="theory-2.5.4-p1"></a>
Follow an O₃ molecule that has just entered a drop. It wanders in random steps until it leaves or meets S(IV). How deep does it get?

<a id="theory-2.5.4-p2"></a>
Two numbers decide. The *diffusivity* $\kappa$ says how fast molecules spread through still water, in m² s⁻¹, as it did for [particles in §3.5](../properties/brownian-motion.md#theory-3.5.1-p3). We use a round $\kappa=1.0\times10^{-9}$ for O₃. The loss frequency $\omega$ is the fraction of the O₃ in the water that reacts each second. It is $k_{\text{O}_3}$ times the concentration of S(IV), where $\nu$ in [Equation 2.5.3.4](#theory-2.5.3-eq4) followed the S(IV). Together they give a length, the *reaction depth*.

<a id="theory-2.5.4-eq1"></a>
[Equation 2.5.4.1](#theory-2.5.4-eq1) · How far O₃ gets before it reacts

$$
\delta=\sqrt{\frac{\kappa}{\omega}} .
$$

<a id="theory-2.5.4-p3"></a>
In drop A an O₃ molecule lasts 0.28 s in the water, and $\delta$ is **17 µm**. That is more than the 10 µm radius, so O₃ fills the drop. In drop B there is 30 times as much S(IV), and it reacts 27 times as readily. O₃ lasts 0.35 ms, and $\delta$ is **0.60 µm**. The middle of drop B has almost no O₃. Sulfate forms this way mostly in a skin near the surface.

<a id="theory-2.5.4-p4"></a>
How much does that cost? Let $\eta$ be the rate over the whole drop divided by the rate if O₃ were mixed through it [[1]](#sp "Seinfeld & Pandis (2016) · pp. 521–522, Eqs. 12.104–12.110 · Steady diffusion with first-order loss in a sphere and the ratio of the average rate to the surface rate.").

<a id="theory-2.5.4-eq2"></a>
[Equation 2.5.4.2](#theory-2.5.4-eq2) · Share of the well-mixed rate

$$
\eta=\frac{3\delta}{r_\text{d}}\left(\coth\frac{r_\text{d}}{\delta}-\frac{\delta}{r_\text{d}}\right).
$$

<a id="theory-2.5.4-p5"></a>
When $\delta$ is much larger than the drop, $\eta$ is one. When $\delta$ is much smaller, $\eta$ is close to $3\delta/r_\text{d}$, the share of the drop’s volume that lies within $\delta$ of its surface. For drop B that shortcut gives 0.18, and the full formula gives 0.17. The lifetime of all the SO₂ against O₃ grows from 3.7 min to **22 min**. In drop A, $\eta$ is 0.98 and 49 h becomes 50 h, so B is still over 100 times as fast.

<a id="theory-2.5.4-p6"></a>
Does the same happen to other molecules? Mixing across the drop takes about $r_\text{d}^2/(\pi^2\kappa)$, or 0.01 s [[1]](#sp "Seinfeld & Pandis (2016) · p. 511, Eq. 12.75 · Characteristic time of diffusion in a drop."). S(IV) and H₂O₂ last at least 7 s in the water, so they spread evenly. Of our two drops, only B shows a large effect of diffusion inside the water, and only for O₃. Can the air still refill B? Its two loss frequencies together give an initial SO₂ lifetime of about 14 min, much longer than the 12 s trip through the air.

<a id="theory-2.5.4-p7"></a>
Go back to the [figure](#theory-2.5.3-fig1). The solid O₃ line leaves the dashed one near pH 5 and crosses the H₂O₂ line at pH 5.8 instead of 5.5. The band shows what size does. For the same water, small drops have more skin and stay closer to the dashed line.

<a id="theory-2.5.4-p8"></a>
Our 22 min is no better than its inputs. A recommended diffusivity for O₃, 1.85 times ours, would make it 16 min [[6]](#ammann "Ammann et al. (2013) · p. 8060, sheet VI.A1.1 · Evaluated diffusivity of O₃ in water at 298 K. The lifetime is our calculation."), and the sulfite coefficient alone is uncertain by 40% [[1]](#sp "Seinfeld & Pandis (2016) · p. 286, Eq. 7.80 · Stated uncertainty of the sulfite and O₃ rate coefficient.").

<a id="theory-2.5.4-p9"></a>
Has anyone tested such a calculation? In [chamber clouds](../../studies/literature/cloud8-sulfur/index.md), O₃ oxidized SO₂ in drops that had formed on small particles. A model with rates from bulk water and O₃ diffusing inside the drops came within a factor of two of the measured particle growth in 17 of 31 runs. Where the particles were less acidic, the authors called the agreement a coincidence, because the ammonia that sets the pH was uncertain [[7]](#hoyle "Hoyle et al. (2016) · §3.2, pp. 1701–1702, p. 1705, Table 4, and pp. 1708–1709 · Model of O₃ transport in drops, measured against modeled growth in each run (our count), and the unknown ammonia in the more neutral runs."). That uncertainty leaves the thin reaction layer we predict at high pH largely untested.

<details class="theory-proof">
<summary>Show full derivation · Resistance outside the drop and diffusion inside it (Equations 2.5.4.3 to 2.5.4.7)</summary>

<a id="theory-2.5.4-p10"></a>
**Outside.** Gas diffuses toward one drop at a steady rate, and the same flow must then cross the surface. Write that flow in two ways and set them equal.

<a id="theory-2.5.4-p11"></a>
Let $c$ be the concentration of a gas in the air. It is $c_\infty$ far from the drop, $c_\text{s}$ at the surface and $c_\text{eq}$ if the surface were in balance with the water. The diffusivity in air is $\kappa_\text{g}$, for which we use a round 10⁻⁵ m² s⁻¹. Molecules move with a mean speed $\bar v$ in m s⁻¹ and enter with probability $\alpha$ when they strike. Steady diffusion toward a sphere carries $4\pi r_\text{d}\kappa_\text{g}(c_\infty-c_\text{s})$. Molecules strike each unit of surface at a rate of $\bar v/4$ times their concentration, and a share $\alpha$ of them enters. Molecules also leave the water, at the rate that would balance $c_\text{eq}$. Divide both flows by the volume of the drop.

<a id="theory-2.5.4-eq3" tabindex="-1"></a>
[Equation 2.5.4.3](#theory-2.5.4-eq3) · The same flow through air and surface

$$
\begin{aligned}
\text{flow}&=\frac{3\kappa_\text{g}}{r_\text{d}^2}(c_\infty-c_\text{s})\\[4pt]
&=\frac{3\alpha\bar v}{4r_\text{d}}(c_\text{s}-c_\text{eq}) .
\end{aligned}
$$

<a id="theory-2.5.4-p12"></a>
Solve each line for its difference in concentration and add them, so that $c_\text{s}$ drops out. [The two resistances add](../thermodynamics/condensation-kinetics.md#theory-4.4.1) [[1]](#sp "Seinfeld & Pandis (2016) · p. 523, Eq. 12.116 · Gas diffusion and surface transfer to a drop combined in series."). Each volume of air holds only a volume $\varphi$ of drops, so divide by $\varphi$ to get the mean time a gas molecule waits.

<a id="theory-2.5.4-eq4" tabindex="-1"></a>
[Equation 2.5.4.4](#theory-2.5.4-eq4) · Time for a drop to take up a gas molecule

$$
\text{time}=\frac{1}{\varphi}\left(\frac{r_\text{d}^2}{3\kappa_\text{g}}+\frac{4r_\text{d}}{3\alpha\bar v}\right).
$$

<a id="theory-2.5.4-p13"></a>
For SO₂, $\bar v=314$ m s⁻¹ and $\alpha=0.11$. The bracket is 3.33 + 0.39 = 3.72 µs, and dividing by $3.0\times10^{-7}$ gives 12 s. In balance, visits to the water take up a share $\xi$ of the time, so each lasts 12.4 × 0.0037 = 0.046 s.

<a id="theory-2.5.4-p14"></a>
**Inside.** Let $x$ be the distance from the center and $q$ the concentration of O₃ in the water, with $q_\text{s}$ just under the surface. We assume a steady state, one pH and an even spread of S(IV). Diffusion then replaces what reacts. Substitute $u=xq$, and the equation becomes $\kappa u''=\omega u$. Its solution that stays finite at the center is a hyperbolic sine.

<a id="theory-2.5.4-eq5" tabindex="-1"></a>
[Equation 2.5.4.5](#theory-2.5.4-eq5) · O₃ from the center to the surface

$$
\begin{aligned}
&\kappa\left(\frac{d^2q}{dx^2}+\frac2x\frac{dq}{dx}\right)=\omega q,\\[4pt]
&q=q_\text{s}\,\frac{r_\text{d}}{x}\,\frac{\sinh(x/\delta)}{\sinh(r_\text{d}/\delta)} .
\end{aligned}
$$

<a id="theory-2.5.4-p15"></a>
In steady state, everything that reacts has come in through the surface. The inflow per volume of drop is $3\kappa/r_\text{d}$ times the slope of $q$ at the surface. Divide it by $\omega q_\text{s}$, the rate of a mixed drop.

<a id="theory-2.5.4-eq6" tabindex="-1"></a>
[Equation 2.5.4.6](#theory-2.5.4-eq6) · From the surface slope to $\eta$

$$
\begin{aligned}
\left.\frac{dq}{dx}\right|_{r_\text{d}}&=q_\text{s}\left(\frac1\delta\coth\frac{r_\text{d}}{\delta}-\frac1{r_\text{d}}\right),\\[4pt]
\eta&=\frac{3\kappa}{r_\text{d}\,\omega q_\text{s}}\left.\frac{dq}{dx}\right|_{r_\text{d}} .
\end{aligned}
$$

<a id="theory-2.5.4-p16"></a>
With $\kappa/\omega=\delta^2$ this is [Equation 2.5.4.2](#theory-2.5.4-eq2). For small drops it approaches $1-r_\text{d}^2/(15\delta^2)$, and for large ones $3\delta/r_\text{d}$. In drop B, $r_\text{d}/\delta=16.8$, and the center holds about two millionths of the O₃ found at the surface. Last, let $\gamma$ be the *net uptake probability*, the share of all collisions with the drop that end in reaction. Molecules strike each unit of surface at $\bar vc_\infty/4$. If entry and gas diffusion cost nothing, the water under the surface holds $HRTc_\infty$.

<a id="theory-2.5.4-eq7" tabindex="-1"></a>
[Equation 2.5.4.7](#theory-2.5.4-eq7) · Reactions per collision

$$
\gamma=\frac{4r_\text{d}\,\omega\,\eta\,HRT}{3\bar v} .
$$

<a id="theory-2.5.4-p17"></a>
For O₃ in drop B, $\omega=2{,}820$ s⁻¹, $HRT=0.269$ and $\bar v=363$ m s⁻¹. The result is $4.7\times10^{-6}$. An entry probability of 10⁻³ would lower it by only 0.5%.

</details>

### How much sulfate does drop B make?

<a id="theory-2.5.4-p18"></a>
In 30 min drop B turns 1.91 ppb of its 2.0 ppb of SO₂ into sulfate, 1.46 of it by O₃ and 0.45 by H₂O₂. The ceiling of 1.0 ppb is gone, because O₃ is fast at this pH and there is 40 ppb of it. As S(IV) runs down, O₃ gets deeper and the lifetime against it shortens, so the 22 min holds only at the start. But this result leans on the buffer. Each sulfate brings two H⁺, so holding the pH at 6 takes up to about 3.8 ppb of base, almost twice the SO₂.

<a id="theory-2.5.4-p19"></a>
The code prints the dissolved percentage of SO₂, the initial lifetimes against H₂O₂ and O₃ in minutes, and the sulfate formed in ppb. It takes one-second steps and leaves out the short trip through the air and across the surface, which changes either amount by less than 1% in drops of this size.

```python
import numpy as np
# Change these: water (g/m3), drop radius (m), totals (ppb).
water, radius, minutes = 0.30, 10e-6, 30
so2_total, h2o2_total, o3_total = 2.0, 1.0, 40.0

molar_volume = 0.082057 * 298.15  # RT, L of gas per mol at 1 atm
volume_ratio = water * 1e-6  # L of water per L of air
diffusivity = 1e-9  # O3 in water, m2/s

print("ID  SO2(%)  H2O2   O3  SO4")
for drop, pH in {"A": 4.5, "B": 6.0}.items():
    acid = 10**-pH  # H+, mol/L
    # Whole SO2, bisulfite and sulfite for each whole SO2
    forms = np.array([1, 1.3e-2 / acid, 1.3e-2 * 6.6e-8 / acid**2])
    # Henry's law constants of S(IV), H2O2 and O3, mol/L/atm
    henry = np.array([1.23 * forms.sum(), 1e5, 1.1e-2])
    ratio = henry * molar_volume * volume_ratio
    share = ratio / (1 + ratio)  # dissolved share of each
    forms /= forms.sum()
    # Loss of S(IV) for each mol/L of oxidant, L/mol/s
    k_h2o2 = 7.5e7 * acid * forms[1] / (1 + 13 * acid)
    k_o3 = forms @ [2.4e4, 3.7e5, 1.5e9]  # for the three forms

    left = np.array([so2_total, h2o2_total, o3_total])  # ppb
    for second in range(minutes * 60):
        s4, h2o2, o3 = henry * left * (1 - share) * 1e-9  # mol/L
        depth = np.sqrt(diffusivity / (k_o3 * s4))  # m
        z = radius / depth
        mixed = 3 / z * (1 / np.tanh(z) - 1 / z)  # eta above
        # Loss frequency of all the SO2 to each oxidant, 1/s
        loss = share[0] * np.array([k_h2o2 * h2o2, k_o3 * o3 * mixed])
        if second == 0:
            lifetime = 1 / loss / 60
        made = loss * left[0]  # ppb in this second
        left = left - [made.sum(), *made]
    h, o = lifetime
    print(f"{drop}   {100 * share[0]:5.2f}  {h:4.0f} {o:4.0f}"
          f" {so2_total - left[0]:4.2f}")
```

```text
ID  SO2(%)  H2O2   O3  SO4
A    0.37    33 2995 0.76
B   11.12    37   22 1.91
```

<a id="theory-2.5.4-p20"></a>
In drop A the SO₂ lasts 2,995 min against O₃, or 50 h. Which drop will notice a change of radius? Predict, then set `radius` to `1e-6` and to `30e-6`. At held pH, B makes 2.00 and then 1.34 ppb. A stays at 0.76. The code includes diffusion inside the drop. At 30 µm the trip through the air and across the surface also matters. Including it lowers B’s 1.34 to 1.30 ppb.

<a id="theory-2.5.4-p21"></a>
Particula can run such a budget as a [gas mechanism](../../guide/processes/gas-chemistry.md#write-and-bind-a-mechanism) if you supply the rate coefficients for the total amounts. You must work out the pH, solubility and diffusion yourself.

### What if nothing holds the pH?

<a id="theory-2.5.4-p22"></a>
Now take the buffer out of drop B and let the acid stay. The code above holds the pH, so this case needs the charge balance derived below. How much sulfate does it still make in 30 min? The answer is **0.80 ppb** instead of 1.91. The first sulfate brings acid, sulfite nearly disappears, and O₃ loses its fast partner. The pH falls below 5.5 in the first minute and to 4.3 in five. The product shuts down the reaction that made it. The H₂O₂ path hardly depends on pH, and it now makes 0.74 ppb instead of 0.45, because O₃ takes less of the SO₂.

| Sulfate after 30 min | Drop A | Drop B |
| --- | ---: | ---: |
| pH held (ppb) | 0.76 | 1.91 |
| of which by O₃ (ppb) | 0.015 | 1.46 |
| No buffer (ppb) | 0.75 | 0.80 |
| Final pH, no buffer | 3.6 | 3.7 |

<a id="theory-2.5.4-p23"></a>
Drop B began with 30 times the dissolved sulfur of A, and without a buffer it ends almost where A does. Real cloud water also gains acid and base. Ammonia and dust can take up acid, and nitric acid can add to it [[3]](#pye "Pye et al. (2020) · §§7.2.1–7.2.2, pp. 4850–4851 · Acids and bases that control the pH of cloud water.").

<details class="theory-proof">
<summary>Show full derivation · Charge balance in a drop without a buffer (Equations 2.5.4.8 and 2.5.4.9)</summary>

<a id="theory-2.5.4-p24"></a>
A drop carries no net charge, so its positive and negative ions must balance at every moment. Let $Z$ be the net charge, in mol L⁻¹, of ions that neither evaporate nor react. It is positive if the drop began with extra base and negative if it began with extra acid. The starting pH fixes it, and it stays constant.

<a id="theory-2.5.4-eq8" tabindex="-1"></a>
[Equation 2.5.4.8](#theory-2.5.4-eq8) · Positive charge equals negative charge

$$
\begin{aligned}
&[\text{H}^+]+Z=\frac{K_\text{w}}{[\text{H}^+]}\\[4pt]
&\quad+[\text{HSO}_3^-]+2[\text{SO}_3^{2-}]\\[4pt]
&\quad+[\text{S(VI)}]\,\frac{[\text{H}^+]+2K_6}{[\text{H}^+]+K_6} .
\end{aligned}
$$

<a id="theory-2.5.4-p25"></a>
The first term on the right is OH⁻ from water, with $K_\text{w}=1.0\times10^{-14}$ mol² L⁻². The last is sulfate, some of which holds on to one H⁺ as HSO₄⁻, with $K_6=1.02\times10^{-2}$ mol L⁻¹ [[1]](#sp "Seinfeld & Pandis (2016) · p. 272, Table 7.4, and p. 301, Table 7A.1 · Ionization constants of water and of HSO₄⁻ at 298 K."). As $[\text{H}^+]$ grows, the left side rises and the right side falls, so there is one solution. Solve it after each time step, then recompute every share, $k_{\text{O}_3}$ and $\eta$. Drop A starts with $Z=-31$ µmol L⁻¹ and B with +31.

<a id="theory-2.5.4-p26"></a>
You can check the end by hand. One ppb converted is 136 µmol of sulfate per liter of our cloud water. By 30 min S(IV) ions and OH⁻ hardly count, and nearly all the sulfate has given up both H⁺.

<a id="theory-2.5.4-eq9" tabindex="-1"></a>
[Equation 2.5.4.9](#theory-2.5.4-eq9) · Final H⁺, in µmol per liter

$$
\begin{aligned}
{[\text{H}^+]}&\approx2[\text{S(VI)}]-Z,\\[4pt]
\text{A}&:\ 2\times102+31=235,\\
\text{B}&:\ 2\times109-31=187 .
\end{aligned}
$$

<a id="theory-2.5.4-p27"></a>
These give pH 3.6 and 3.7. We left out carbon dioxide, ammonia and nitric acid. Adding 420 parts per million of carbon dioxide changes B by less than 0.01 ppb. Ammonia would matter more, because it is a base.

</details>

### Is this a reaction at the surface?

<a id="theory-2.5.4-p28"></a>
In drop B, O₃ makes sulfate mostly in a thin skin. Is getting in the hard part? Only about 5 in a million collisions of O₃ with drop B end in reaction. That share is the *net uptake probability*. The entry probability of O₃ is known only as a lower limit, above 1 in 1,000 at 298 K [[6]](#ammann "Ammann et al. (2013) · p. 8060, sheet VI.A1.1 · Lower limit of the bulk accommodation coefficient of O₃ on water at 298 K."). So at least 200 times as many molecules enter as react. The others wander back out, so entry does not set the pace. To reproduce this estimate with Particula’s [reactive uptake](../../guide/processes/resolved-chemistry.md#choose-the-uptake-probability), use the reaction probability from [Equation 2.5.4.7](#theory-2.5.4-eq7) as `gamma` and omit `diffusion_m2_per_s`. The calculation assumes negligible gas diffusion resistance. Supply the gas diffusivity to test that assumption.

<a id="theory-2.5.4-p29"></a>
But a thin skin is still water. Our 0.60 µm is about 2,000 water molecules deep, so the reaction we calculated is in *bulk* water, the ordinary liquid beneath the surface. A reaction belongs to the surface when a reactant gathers there, in the outermost layers, and reacts before it mixes in.

<a id="theory-2.5.4-p30"></a>
Another sulfur ion shows the difference. Thiosulfate, S₂O₃²⁻, gathers at the surface of water, while sulfite in the same study showed little preference for it [[8]](#deal "Deal et al. (2025) · Abstract and §3.1.1 · Surface preference of thiosulfate, sulfite and sulfate."). In drops of 25 µm radius exposed to O₃, a model constrained by measurements assigned about 65% of the first thiosulfate step to the surface at pH 5 [[8]](#deal "Deal et al. (2025) · Abstract, §3.2 with Fig. 4, and §3.3 · Modeled surface share of the first thiosulfate and O₃ step, and the drops used."). Those drops were far more concentrated than cloud water. For sulfite in drops as dilute as ours, we found no measured surface share.

<a id="theory-2.5.4-p31"></a>
We also left out other paths. Traces of iron and manganese let ordinary oxygen oxidize S(IV), and published rates for that disagree [[1]](#sp "Seinfeld & Pandis (2016) · pp. 291–295, Eq. 7.102 · Oxidation by O₂ catalyzed by iron and manganese, and the disagreement among rate laws.").

> How much SO₂ dissolves? How long does it last there? Can the air replace it that fast? In A only 0.37% dissolves, but it reacts in 7 s and the air keeps up. That gives all the SO₂ a lifetime of 33 min at first. Then the supply of H₂O₂ dwindles. In B the higher pH changes little for H₂O₂ but lets O₃ react rapidly near the surface. That advantage lasts only while the water can neutralize the acid it makes.

<a id="theory-2.5.4-p32"></a>
Return to §2.4. With the lifetimes we chose there, one third of the released SO₂ became sulfate and the rest deposited. Now let the air pass once through the cloud of A drops first. The cloud converts 0.38, and one third of the remaining 0.62 follows in clear air. The total is **0.59** instead of 0.33. This assumes that nothing rains out or deposits in the cloud, and that the drops evaporate and leave their sulfate in the air. [Section 6.4](../clouds/cloud-processing-wet-deposition.md#theory-6.4.1-p10) lets half of the cloud water fall as rain that lands instead.

<a id="theory-2.5.4-p33"></a>
At fixed pH and liquid water content, changing the radius alone changed how much sulfate B made. Real clouds contain drops of many sizes. How do we describe a cloud, or an aerosol, of many sizes? [Section 3.1](../properties/size-distributions.md) begins there.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §7.1, pp. 266–267, Eq. 7.1, pp. 268–270, Eqs. 7.3 and 7.6–7.9 and Tables 7.2 and 7.3, p. 272, Eq. 7.13 and Table 7.4, pp. 275–276, Eqs. 7.40–7.42, pp. 281–282, p. 286, Eq. 7.80, p. 289, Eq. 7.84 and Fig. 7.17, pp. 291–295, Eq. 7.102, p. 301, Table 7A.1, p. 304, Table 7A.7, p. 510, Eq. 12.71, p. 511, Eq. 12.75, pp. 521–522, Eqs. 12.104–12.110, and p. 523, Eq. 12.116. Return to [liquid water](#theory-2.5.1-p1), [Henry’s law](#theory-2.5.1-p2), [the dissolved share](#theory-2.5.1-p4), [the constants](#theory-2.5.1-p5), [ionization](#theory-2.5.2-p1), [its speed](#theory-2.5.2-p2), [pH](#theory-2.5.2-p3), [H₂O₂ and O₃ solubility](#theory-2.5.2-p7), [the rate laws](#theory-2.5.3-p7), [colder clouds](#theory-2.5.3-p13), [the H₂O₂ rate](#theory-2.5.3-p22), [diffusion with reaction](#theory-2.5.4-p4), [mixing time](#theory-2.5.4-p6), [uncertain inputs](#theory-2.5.4-p8), [resistances in series](#theory-2.5.4-p12), [the charge balance](#theory-2.5.4-p25) or [metals](#theory-2.5.4-p31).

<a id="sander"></a>
[2] R. Sander (2023). “Compilation of Henry’s law constants (version 5.0.0) for water as solvent.” *Atmospheric Chemistry and Physics* 23, 10901–12440. [doi:10.5194/acp-23-10901-2023](https://doi.org/10.5194/acp-23-10901-2023). P. 10914. Return to [the H₂O₂ constant](#theory-2.5.1-p5).

<a id="pye"></a>
[3] H. O. T. Pye et al. (2020). “The acidity of atmospheric particles and clouds.” *Atmospheric Chemistry and Physics* 20, 4809–4888. [doi:10.5194/acp-20-4809-2020](https://doi.org/10.5194/acp-20-4809-2020). §§7.2.1–7.2.2, pp. 4850–4851. Return to [measured pH](#theory-2.5.2-p6) or [acids and bases](#theory-2.5.4-p23).

<a id="goldberg"></a>
[4] R. N. Goldberg and V. B. Parker (1985). “Thermodynamics of solution of SO₂(g) in water and of aqueous sulfur dioxide solutions.” *Journal of Research of the National Bureau of Standards* 90, 341–358. [doi:10.6028/jres.090.024](https://doi.org/10.6028/jres.090.024). P. 353, Table 9. Return to [the independent constants](#theory-2.5.2-p10).

<a id="yang"></a>
[5] M. Yang et al. (2011). “Atmospheric sulfur cycling in the southeastern Pacific – longitudinal distribution, vertical profile, and diel variability observed during VOCALS-REx.” *Atmospheric Chemistry and Physics* 11, 5079–5097. [doi:10.5194/acp-11-5079-2011](https://doi.org/10.5194/acp-11-5079-2011). Pp. 5088–5089 and 5094. Return to [the sampled clouds](#theory-2.5.3-p20) or [their limits](#theory-2.5.3-p21).

<a id="ammann"></a>
[6] M. Ammann et al. (2013). “Evaluated kinetic and photochemical data for atmospheric chemistry: Volume VI – heterogeneous reactions with liquid substrates.” *Atmospheric Chemistry and Physics* 13, 8045–8228. [doi:10.5194/acp-13-8045-2013](https://doi.org/10.5194/acp-13-8045-2013). Pp. 8060 and 8097. Return to [the rate at 283 K](#theory-2.5.3-p22), [entry of SO₂](#theory-2.5.3-p23), [the diffusivity of O₃](#theory-2.5.4-p8) or [entry of O₃](#theory-2.5.4-p28).

<a id="hoyle"></a>
[7] C. R. Hoyle et al. (2016). “Aqueous phase oxidation of sulphur dioxide by ozone in cloud droplets.” *Atmospheric Chemistry and Physics* 16, 1693–1712. [doi:10.5194/acp-16-1693-2016](https://doi.org/10.5194/acp-16-1693-2016). §3.2, pp. 1701–1702, p. 1705, Table 4, and pp. 1708–1709. Return to [the chamber test](#theory-2.5.4-p9).

<a id="deal"></a>
[8] A. M. Deal et al. (2025). “The role of the droplet interface in controlling the multiphase oxidation of thiosulfate by ozone.” *Chemical Science* 16, 7270–7283. [doi:10.1039/d5sc00379b](https://doi.org/10.1039/d5sc00379b). Abstract, §3.1.1, §3.2 with Fig. 4, and §3.3. Return to [thiosulfate at the surface](#theory-2.5.4-p30).

<a id="wh"></a>
[9] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). Pp. 260–262, Eqs. 6.42–6.44. P. 261, Eq. 6.45. Return to [the dissolved share](#theory-2.5.1-p4) or [the two ionization steps](#theory-2.5.2-p1).

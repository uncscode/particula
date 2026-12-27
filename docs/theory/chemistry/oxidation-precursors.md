---
theorySection: true
theorySymbols:
  f: local-nitric-oxide-share@theory-2.4.1-p6
  α: local-organic-nitrate-branch@theory-2.4.1-p7
  C: local-organic-mass-concentration@theory-2.4.2-p2
  ξ: local-product-particle-share@theory-2.4.2-p2
  Y: local-mass-yield@theory-2.4.2-p5
  Q: local-condensable-mass@theory-2.4.2-p23
  m: local-new-particle-mass@theory-2.4.2-p23
  b: local-converted-fraction@theory-2.4.3-p3
  t: local-elapsed-time@theory-2.4.3-p3
description: Follow the carbon from one oxidized vapor into particles, find why more NO can leave less of it there, and compare it with sulfuric and nitric acid.
---

# 2.4 Oxidation pathways and aerosol precursors

<a id="theory-2.4"></a>
<a id="theory-2.4-fig1"></a>
![Two air parcels each react the same five gas molecules with ten carbons apiece. With little NO, 21 of the 50 carbons end up inside a particle. With more NO, 9 of the 50 end up inside a particle of the same size. All the other carbons stay in the gas around the particles.](../../images/oxidation-precursors/toc.svg)

<a id="theory-2.4-p1"></a>
When the hydroxyl radical (OH) attacks carbon monoxide, the carbon leaves as CO₂ and stays in the gas, as we saw in [§2.3](ozone-chemistry.md#theory-2.3.2-p2). Now take a vapor with ten carbon atoms per molecule. Two model parcels of air each lose 1.00 part per billion (ppb) of it to OH. In parcel A, **42%** of the carbon that reacted is now in particles. In parcel B, **18%** is. The parcels differ only in how much nitric oxide (NO) they hold. Which parcel holds more NO? Parcel B, the one with less carbon in particles. For each vapor molecule that reacts, B also makes 0.64 molecules of nitrogen dioxide (NO₂), against 0.16 in A, and that NO₂ can lead to ozone. So the parcel that does more for ozone leaves less than half as much carbon in particles. Losing a gas and making a particle are different things. Of the molecules that react, how much ends up in a particle, and what decides it?

## Knowledge graph

<a id="theory-2.4-fig2"></a>
![Knowledge map. In the center, two model parcels lose the same amount of gas. With little NO, 42% of the reacted carbon is in particles. With more NO, 18% is. Above, deposition competes with ozone, NO₃ and OH for the gas, and ozone and NO₃ need a carbon double bond. An arrow shows that attack makes RO₂. RO₂ meeting HO₂ gives a hydroperoxide. RO₂ meeting NO gives a carbonyl and NO₂, with some organic nitrate. That choice sets product volatility, which points to the central comparison. A return arrow shows that NO₂ can lead to ozone. Below, absorbing organic mass holds semivolatile products, and more mass holds more of them. A dashed arrow shows that it hardly matters to sulfuric acid, which stays in the particle. OH makes sulfuric acid from SO₂ and nitric acid from NO₂. Ammonia holds nitric acid in the particle, cold and humidity help it stay, and it can leave again.](../../images/oxidation-precursors/graph.svg)

<a id="theory-2.4-p2"></a>
Start with the contrast in the middle. Both parcels lose the same gas. Each dot is 2% of the carbon that reacted, filled if it is in the particle and open if it is still gas. At the top left, four things compete for the gas. They are OH, ozone, the nitrate radical (NO₃) and the ground. Uptake at the ground is called *deposition*. After an oxidant attacks an organic vapor, a peroxy radical can form, written RO₂. At the top right, RO₂ meets either hydroperoxyl (HO₂) or NO. That meeting sets how easily the products evaporate, which is the arrow down to the middle. The arrow up from the bottom right is the second influence. Organic material already in the particles holds *semivolatile* products, those that split between gas and particle. More of it holds more of them.

<a id="theory-2.4-p3"></a>
Now follow the arrow that turns back at the top. NO steers RO₂ toward products that, in our example, mostly stay in the gas. The same reaction makes NO₂, which sunlight can use to make ozone. Ozone in turn attacks vapors that have a carbon–carbon double bond.

<a id="theory-2.4-p4"></a>
The two acids at the bottom left show where the rule about organic mass stops. OH makes both, sulfuric acid (H₂SO₄) from sulfur dioxide (SO₂) and nitric acid (HNO₃) from NO₂. The dashed arrow says that organic mass hardly matters to H₂SO₄, which stays in the particle with or without it. HNO₃ can go either way. Ammonia (NH₃) can hold it in the particle, and cold or humid air helps it stay. Return to the top left, where a gas meets its first oxidant. Which oxidants can attack it, and how fast?

<a id="theory-2.4.1"></a>
## 2.4.1 Oxidants and precursor structure

<a id="theory-2.4.1-p1"></a>
A gas whose reaction products can end up in particles is a *precursor*. The bonds in the molecule decide which oxidants can attack it. OH can pull a hydrogen atom off a chain of single bonds [[1]](#sp "Seinfeld & Pandis (2016) · §6.10.1, p. 215 · OH removes hydrogen from alkanes."), and it adds to double bonds and to rings like the one in toluene [[1]](#sp "Seinfeld & Pandis (2016) · §6.10.2.1, p. 223, and §6.10.3, p. 229 · OH adds to alkenes and mostly adds to aromatic rings."). Ozone adds across a carbon–carbon double bond. NO₃ adds to double bonds too and matters most at night [[1]](#sp "Seinfeld & Pandis (2016) · §§6.10.2.2–6.10.2.3, pp. 225 and 227 · NO₃ and ozone addition to alkenes.").

<a id="theory-2.4.1-p2"></a>
Take α-pinene, C₁₀H₁₆, a vapor given off by pines and other conifers. It has one double bond, so all three can attack it [[1]](#sp "Seinfeld & Pandis (2016) · §6.11.2, p. 242 · α-Pinene in conifers, its double bond and its three oxidants."). At one set of oxidant levels, it lasts about 3.4 h against OH, 4.6 h against ozone and 6 min against NO₃. Toluene has no such double bond and lasts for days against OH [[1]](#sp "Seinfeld & Pandis (2016) · p. 232, Table 6.8 · Lifetimes at 1.5 × 10⁶ OH, 7 × 10¹¹ ozone and 4.8 × 10⁸ NO₃ molecules per cubic centimeter. The OH and NO₃ levels are 12-hour averages."). Each number treats one oxidant as the only sink. Where several sinks act together, [their loss rates add](../thermodynamics/residence-times.md#theory-1.2.3-p1). A short lifetime tells us that the vapor disappears quickly. It says nothing yet about what the vapor becomes.

### What does the peroxy radical meet?

<a id="theory-2.4.1-p3"></a>
Our two parcels hold a synthetic vapor with the same formula as α-pinene, and only OH attacks it. OH adds to the molecule and O₂ joins almost at once. The result is an *organic peroxy radical*, RO₂, where R stands for the rest of the molecule.

<a id="theory-2.4.1-eq1"></a>
[Equation 2.4.1.1](#theory-2.4.1-eq1) · From vapor to peroxy radical

$$
\begin{aligned}
&\text{C}_{10}\text{H}_{16}+\text{OH}+\text{O}_2\\
&\quad\rightarrow\text{C}_{10}\text{H}_{17}\text{O}_3 .
\end{aligned}
$$

<a id="theory-2.4.1-p4"></a>
Two partners now compete for each RO₂ [[1]](#sp "Seinfeld & Pandis (2016) · §6.10.1, p. 216 · Alkyl radicals become RO₂, which then reacts with NO, HO₂ and others."). If HO₂ gets there first, the product is a *hydroperoxide*, ROOH. If NO gets there first, one of two things happens. NO can stay on, which makes an *organic nitrate*, RONO₂. More often NO takes an oxygen atom and leaves as NO₂. What remains is an alkoxy radical, RO. In our tree RO opens its ring, and then O₂ removes a hydrogen [[1]](#sp "Seinfeld & Pandis (2016) · p. 245, Fig. 6.26 · α-Pinene alkoxy radical opens the ring and reacts with O₂ to give pinonaldehyde and HO₂."). That leaves a *carbonyl*, a molecule with a carbon–oxygen double bond, and an HO₂.

<a id="theory-2.4.1-eq2"></a>
[Equation 2.4.1.2](#theory-2.4.1-eq2) · Hydroperoxide, organic nitrate or carbonyl

$$
\begin{aligned}
&\text{C}_{10}\text{H}_{17}\text{O}_3+\text{HO}_2\\
&\quad\rightarrow\text{C}_{10}\text{H}_{18}\text{O}_3+\text{O}_2,\\[4pt]
&\text{C}_{10}\text{H}_{17}\text{O}_3+\text{NO}\\
&\quad\rightarrow\text{C}_{10}\text{H}_{17}\text{NO}_4,\\[4pt]
&\text{C}_{10}\text{H}_{17}\text{O}_3+\text{NO}+\text{O}_2\\
&\quad\rightarrow\text{C}_{10}\text{H}_{16}\text{O}_2+\text{NO}_2+\text{HO}_2 .
\end{aligned}
$$

<a id="theory-2.4.1-p5"></a>
Every product still has ten carbons. The hydroperoxide and the organic nitrate keep the whole carbon skeleton. On the way to the carbonyl one carbon–carbon bond breaks, but it was part of a ring, so the rest of the ring still joins the two ends. In an open chain the same break would split the molecule in two.

### Count the products

<a id="theory-2.4.1-p6"></a>
Each RO₂ meets HO₂ with a frequency of 0.005 s⁻¹ in both parcels. It meets NO with a frequency of 0.00125 s⁻¹ in A and 0.020 s⁻¹ in B. We hold these frequencies constant and count products once every RO₂ has reacted. Two exits compete, as they did for [the energized molecule in §2.1](reaction-kinetics.md#theory-2.1.1-p6), and each takes a share equal to its frequency divided by the sum. Let $f$ be the share of RO₂ that meets NO. Then $f=0.00125/0.00625=0.20$ in A and $0.020/0.025=0.80$ in B.

<a id="theory-2.4.1-p7"></a>
Of the RO₂ that meets NO, let a fraction $\alpha=0.20$ become organic nitrate. The rest becomes carbonyl, with one NO₂ each. Per vapor molecule that reacts, the products number

<a id="theory-2.4.1-eq3"></a>
[Equation 2.4.1.3](#theory-2.4.1-eq3) · Molecules made per vapor molecule reacted

$$
\begin{aligned}
\text{hydroperoxide}&=1-f,\\
\text{organic nitrate}&=\alpha f,\\
\text{carbonyl}&=(1-\alpha)f,\\
\text{NO}_2&=(1-\alpha)f .
\end{aligned}
$$

<a id="theory-2.4.1-p8"></a>
Parcel A makes 0.80 hydroperoxide, 0.04 organic nitrate and 0.16 carbonyl. Parcel B makes 0.20, 0.16 and 0.64. Each set adds to one, so no carbon is missing. The last line gives the NO₂ from the opening, 0.16 in A and 0.64 in B. The step that makes it spends no ozone, so sunlight can turn it into [new ozone](ozone-chemistry.md#theory-2.3.2-p1). That count is a potential. Other reactions may take the NO₂ first, and ozone has losses of its own.

<details class="theory-proof">
<summary>Show full derivation · Where every carbon and nitrogen goes (Equations 2.4.1.4 and 2.4.1.5)</summary>

<a id="theory-2.4.1-p9"></a>
The carbonyl line in [Equation 2.4.1.2](#theory-2.4.1-eq2) adds the two steps below. Each side of the first holds 10 C, 17 H, 1 N and 4 O. Each side of the second holds 10 C, 17 H and 4 O. The organic nitrate holds exactly the atoms of RO₂ and NO together.

<a id="theory-2.4.1-eq4" tabindex="-1"></a>
[Equation 2.4.1.4](#theory-2.4.1-eq4) · Through the alkoxy radical

$$
\begin{aligned}
&\text{C}_{10}\text{H}_{17}\text{O}_3+\text{NO}\\
&\quad\rightarrow\text{C}_{10}\text{H}_{17}\text{O}_2+\text{NO}_2,\\[4pt]
&\text{C}_{10}\text{H}_{17}\text{O}_2+\text{O}_2\\
&\quad\rightarrow\text{C}_{10}\text{H}_{16}\text{O}_2+\text{HO}_2 .
\end{aligned}
$$

<a id="theory-2.4.1-p10"></a>
Now add the products. Each carries ten carbons, so the carbon sum is ten times the number of organic molecules. Each RO₂ that meets NO consumes one NO, so the nitrogen used is $f$ per vapor molecule.

<a id="theory-2.4.1-eq5" tabindex="-1"></a>
[Equation 2.4.1.5](#theory-2.4.1-eq5) · Carbon and nitrogen per vapor molecule reacted

$$
\begin{aligned}
\frac{\text{carbon}}{10}&=(1-f)+\alpha f\\
&\quad+(1-\alpha)f\\
&=1,\\[4pt]
\text{nitrogen}&=\alpha f+(1-\alpha)f\\
&=f .
\end{aligned}
$$

<a id="theory-2.4.1-p11"></a>
In A the 0.20 nitrogen atoms split into 0.04 in organic nitrate and 0.16 in NO₂. In B the 0.80 split into 0.16 and 0.64. These totals hold once every RO₂ has reacted, however fast OH attacked the vapor, as long as the two frequencies stay constant. An RO₂ lives 160 s in A and 40 s in B, so while the vapor is still reacting the products lag slightly behind. Each carbonyl also releases one HO₂. If every one of those met another NO, the NO₂ count would double to 0.32 and 1.28. We leave that second step out of our count.

</details>

<a id="theory-2.4.1-p12"></a>
All of these inputs are invented. With rate coefficients for two smaller peroxy radicals, our frequencies correspond to roughly 6 parts per trillion (ppt) of NO in A and 100 ppt in B, with 10 to 40 ppt of HO₂ [[1]](#sp "Seinfeld & Pandis (2016) · pp. 220 and 235 · Rate coefficients of methyl and isoprene peroxy radicals with NO and HO₂. The conversion to ppt is ours."). For comparison with our $\alpha$ of 0.20, the organic nitrate share in one family of simple peroxy radicals rises from below 0.014 with two carbons to about 0.33 with eight, at 298 K and 1 atm [[1]](#sp "Seinfeld & Pandis (2016) · §6.10.1, p. 216 · Organic nitrate yield from secondary alkyl peroxy radicals rises with carbon number."). The tree is also too simple for real α-pinene. At low NO, one summary puts hydroperoxides of the kind in our tree at only 23% of the products [[1]](#sp "Seinfeld & Pandis (2016) · p. 244, Fig. 6.26 · Hydroxy hydroperoxides among the low-NO products of α-pinene and OH."), against 80% in parcel A. We leave out RO₂ reacting with RO₂, products that react again, and *autoxidation*, in which RO₂ rearranges and takes up more O₂. Autoxidation can compete when NO is below about 100 ppt [[1]](#sp "Seinfeld & Pandis (2016) · §14.1.2, p. 580 · Autoxidation competes when peroxy radicals survive long enough at low NO."), which includes parcel A.

<a id="theory-2.4.1-p13"></a>
The counts are done. Both parcels turned one vapor into the same three organic products, in different amounts. Which of those products stay in the gas?

<a id="theory-2.4.2"></a>
## 2.4.2 Organic volatility and product yields

<a id="theory-2.4.2-p1"></a>
Picture a particle that already holds some organic liquid. A product molecule lands, mixes in and may evaporate again. After a while arrivals and departures balance. A product that evaporates easily is mostly in the gas at that point. Add more organic liquid and the product is spread more thinly through it. Each patch of surface then releases fewer product molecules, so more of the product stays in the particles.

<a id="theory-2.4.2-p2"></a>
Two concentrations describe this balance, both in µg per cubic meter of air. $C_\text{OA}$ is the *absorbing organic mass*, the organic material in the particles that can take up the product. $C^*$ is the product’s *effective saturation concentration*. It is the vapor concentration that would balance the pure liquid product, adjusted for how the product mixes with the rest of the liquid. That adjustment is the [activity coefficient](../thermodynamics/vapor-pressure.md#theory-4.1.2-p2) of §4.1. A high $C^*$ means a volatile product. Let $\xi$ be the share of one product that is in the particles at equilibrium [[1]](#sp "Seinfeld & Pandis (2016) · p. 590, Eqs. 14.41–14.43 · Particle fraction from the effective saturation concentration and the absorbing mass.").

<a id="theory-2.4.2-eq1"></a>
[Equation 2.4.2.1](#theory-2.4.2-eq1) · Share of one product in the particles

$$
\xi=\frac{C_\text{OA}}{C_\text{OA}+C^*} .
$$

<a id="theory-2.4.2-p3"></a>
When $C^*$ equals $C_\text{OA}$, half of the product is in the particles. [Equation 2.4.2.1](#theory-2.4.2-eq1) assumes one well-mixed organic liquid whose molecules have similar molar masses. It also assumes that gas and particles have had time to reach this balance and that the product does not react inside the particle.

<a id="theory-2.4.2-p4"></a>
We assign $C^*=10$ µg m⁻³ to both the hydroperoxide and the organic nitrate and keep all the carbonyl in the gas. We hold $C_\text{OA}$ at 10 µg m⁻³, so $\xi=0.5$ for the first two and 0 for the third. These values are invented. The chemical formulas do not set them. Real ten-carbon products like these are estimated to be more volatile. From two sets of estimated vapor pressures at 298 K, we read a $C^*$ of roughly 50 to 300 µg m⁻³ for the hydroperoxide and 1,000 to 15,000 for the organic nitrate [[2]](#capouet "Capouet & Müller (2006) · p. 1464, Fig. 7 · Their estimates and those of Bonn et al. (2004) for a hydroxy hydroperoxide and a hydroxynitrate from α-pinene, read by eye. The conversion to C* is ours."). Much less of them would enter particles.

### Turn counts into yields

<a id="theory-2.4.2-p5"></a>
Multiply each count by its share $\xi$ and add. Since every product has ten carbons, that sum is the **carbon yield**, the carbon found in particles per carbon atom that reacted. A product with five carbons would count half. The **mass yield** $Y$ is the mass of new particle material per mass of vapor that reacted [[1]](#sp "Seinfeld & Pandis (2016) · p. 576 and pp. 584–585, Eqs. 14.6 and 14.11 · Product yields and the mass yield of particles."). It also needs the mass of each product molecule relative to the vapor molecule. That is 186.25/136.24 = 1.367 for the hydroperoxide and 215.25/136.24 = 1.580 for the organic nitrate.

<a id="theory-2.4.2-eq2"></a>
[Equation 2.4.2.2](#theory-2.4.2-eq2) · Carbon yield and mass yield with one $\xi$

$$
\begin{aligned}
\text{carbon yield}&=\xi(1-f)+\xi\alpha f,\\
Y&=1.367\,\xi(1-f)\\
&\quad+1.580\,\xi\alpha f .
\end{aligned}
$$

<a id="theory-2.4.2-p6"></a>
At 298.15 K and 101,325 Pa, [1.00 ppb of the vapor](../thermodynamics/air-composition.md#theory-1.1.3-eq1) is 5.57 µg m⁻³. Multiply by $Y$, before rounding it, to get the particle mass. In the table, “made” means molecules per vapor molecule reacted.

| Quantity | Parcel A | Parcel B |
| --- | ---: | ---: |
| Share of RO₂ that meets NO, $f$ | 0.20 | 0.80 |
| Hydroperoxide made | 0.80 | 0.20 |
| Organic nitrate made | 0.04 | 0.16 |
| Carbonyl made | 0.16 | 0.64 |
| NO₂ made with the carbonyl | 0.16 | 0.64 |
| Carbon yield | 0.42 | 0.18 |
| Mass yield $Y$ | 0.578 | 0.263 |
| New particle mass (µg m⁻³) | 3.22 | 1.47 |

<a id="theory-2.4.2-p7"></a>
In A, half of the 0.80 and half of the 0.04 are in particles, which gives 0.42. In B the same halves give 0.10 + 0.08 = 0.18. The gap comes from the carbonyl, which holds 64% of the carbon in B and stays in the gas. Each mass yield is larger than the carbon yield because the products picked up oxygen, hydrogen and, in the organic nitrate, nitrogen. The code repeats the sum. Change one of the first three inputs to test another parcel. Both products share one $C^*$ in the code, so it covers only the solid line in the figure that follows.

```python
# Change these three inputs. Meetings with NO are per second.
nitric_oxide_frequencies = {"A": 0.00125, "B": 0.020}
absorbing_mass = 10.0  # organic mass held fixed, ug/m3
organic_nitrate_branch = 0.20  # share of RO2 + NO, the alpha above

hydroperoxyl_frequency = 0.005  # RO2 + HO2, 1/s
saturation_concentration = 10.0  # both condensable products, ug/m3
vapor_molar_mass = 136.238  # C10H16, g/mol
hydroperoxide_molar_mass = 186.251  # C10H18O3, g/mol
organic_nitrate_molar_mass = 215.249  # C10H17NO4, g/mol
vapor_mass_reacted = 5.569  # 1.00 ppb, ug/m3
particle_share = absorbing_mass / (absorbing_mass + saturation_concentration)

print("     NO     Carbon  Mass   Particle  NO2")
print("     share  yield   yield  (ug/m3)   made")
for parcel, frequency in nitric_oxide_frequencies.items():
    nitric_oxide_share = frequency / (frequency + hydroperoxyl_frequency)
    hydroperoxide = 1 - nitric_oxide_share
    organic_nitrate = organic_nitrate_branch * nitric_oxide_share
    carbonyl = nitric_oxide_share - organic_nitrate  # stays in the gas
    nitrogen_dioxide = carbonyl  # one NO2 made with each carbonyl
    carbon_yield = particle_share * (hydroperoxide + organic_nitrate)
    mass_yield = particle_share * (
        hydroperoxide * hydroperoxide_molar_mass
        + organic_nitrate * organic_nitrate_molar_mass
    ) / vapor_molar_mass
    particle_mass = mass_yield * vapor_mass_reacted
    print(
        f"{parcel}    {nitric_oxide_share:.2f}   {carbon_yield:.3f}"
        f"   {mass_yield:.3f}  {particle_mass:.2f}"
        f"      {nitrogen_dioxide:.2f}"
    )
```

```text
     NO     Carbon  Mass   Particle  NO2
     share  yield   yield  (ug/m3)   made
A    0.20   0.420   0.578  3.22      0.16
B    0.80   0.180   0.263  1.47      0.64
```

<a id="theory-2.4.2-fig1"></a>
![Line plot of carbon yield, the share of reacted carbon found in particles, against the share of RO₂ that meets NO, from 0 to 1. A solid line for a less volatile hydroperoxide falls from 0.50 to 0.10, passing parcel A at 0.42 and parcel B at 0.18. A dashed line for a more volatile hydroperoxide rises from about 0.01 to 0.10, passing 0.028 and 0.082 at the same two shares. The lines meet at 0.10, where the only product in particles is the organic nitrate.](../../images/oxidation-precursors/response.svg)

[**Figure 2.4.2.1.**](#theory-2.4.2-fig1) Carbon yield in the synthetic parcels as more of the RO₂ meets NO. On the solid line the hydroperoxide has $C^*=10$ µg m⁻³, and the filled markers are parcels A and B. On the dashed line only that value changes, to 1000 µg m⁻³, and the open markers show the same two shares. Both lines hold the absorbing organic mass and the organic nitrate’s $C^*$ at 10 µg m⁻³ and $\alpha$ at 0.20, and keep the carbonyl in the gas.

<a id="theory-2.4.2-p8"></a>
Follow the solid line from left to right. At the left edge every RO₂ becomes hydroperoxide and half of it is in particles. At the right edge every RO₂ meets NO, a fifth becomes organic nitrate and half of that is in particles. We will come back to the dashed line.

<details class="theory-proof">
<summary>Show a worked check · The same tree in Particula (Equation 2.4.2.3)</summary>

<a id="theory-2.4.2-p9"></a>
You can build this tree with Particula’s [custom reaction mechanisms](../../guide/processes/gas-chemistry.md#write-and-bind-a-mechanism). Enter [Equation 2.4.1.1](#theory-2.4.1-eq1) and the three lines of [Equation 2.4.1.2](#theory-2.4.1-eq2) as four reactions. The coefficients must be whole numbers, so $\alpha$ cannot appear as a fractional product. Split the NO frequency between two reactions instead.

<a id="theory-2.4.2-eq3" tabindex="-1"></a>
[Equation 2.4.2.3](#theory-2.4.2-eq3) · Frequencies of the two NO reactions, in s⁻¹

$$
\begin{aligned}
\text{A, RONO}_2&=0.20\times0.00125\\
&=0.00025,\\
\text{A, carbonyl}&=0.80\times0.00125\\
&=0.00100,\\
\text{B, RONO}_2&=0.20\times0.020\\
&=0.0040,\\
\text{B, carbonyl}&=0.80\times0.020\\
&=0.0160 .
\end{aligned}
$$

<a id="theory-2.4.2-p10"></a>
The HO₂ reaction keeps 0.005 s⁻¹, and any constant frequency will do for OH. We used 0.01 s⁻¹. Set the reaction order of OH, HO₂, NO and O₂ to zero, so that the rate ignores their amounts. The frequencies already include them. Start each at 10 ppb so that it does not run out. Declare the elements in every species, with molar masses summed from one set of atomic masses. Particula then refuses a reaction that loses an atom. Leave NO₂ out of the carbonyl line, for example, and binding fails.

<a id="theory-2.4.2-p11"></a>
Start with 1.00 ppb of vapor and no products, and run for 20,000 s, long after the RO₂ is gone. In Particula 0.5.0 on the CPU, each product matched [Equation 2.4.1.3](#theory-2.4.1-eq3) to within 10⁻⁶ ppb, and the totals of carbon, hydrogen, nitrogen and oxygen held to within 10⁻⁹ ppb. Applying $\xi=0.5$ outside the mechanism gave the yields in the table. This checks our bookkeeping. It says nothing about whether the frequencies, $\alpha$ or $C^*$ suit a real vapor.

</details>

### Does NO lower the yield in a real chamber?

<a id="theory-2.4.2-p12"></a>
The yield was lower with NO for one vapor and higher for another. In a chamber study, OH made from hydrogen peroxide attacked two vapors with and without added NO, at 296 to 298 K and 5 to 8% relative humidity [[3]](#ng "Ng et al. (2007) · p. 5162, Tables 2 and 3 · Matched runs with hydrogen peroxide as the OH source, with one standard deviation."). For α-pinene the mass yield fell. For longifolene, a larger vapor with 15 carbons, it *rose*. Added oxygen and nitrogen can lift a mass yield past 100% [[3]](#ng "Ng et al. (2007) · p. 5163 · Added oxygen and nitrogen atoms allow mass yields above 100%.").

| Vapor | NO added (ppb) | Vapor reacted (ppb) | Mass yield (%) |
| --- | ---: | ---: | ---: |
| α-Pinene | none | 13.8 | 37.9&nbsp;±&nbsp;3.2 |
| α-Pinene | 198 | 13.1 | 21.2&nbsp;±&nbsp;2.0 |
| Longifolene | none | 4.5 | 75.7&nbsp;±&nbsp;7.0 |
| Longifolene | 209 | 4.7 | 110.2&nbsp;±&nbsp;10.0 |

<a id="theory-2.4.2-p13"></a>
In each pair, nearly the same amount of vapor reacted and the mass yield changed by a factor of about 1.5 to 1.8. Equal loss of gas gave unequal particle mass. These runs do not test our tree. The NO was far above that of ordinary air, and the absorbing mass differed between runs. Ozone took part too. The authors estimate that about 35% of the α-pinene was reacting with it when no NO was added, which they judged unlikely to explain the whole difference [[3]](#ng "Ng et al. (2007) · p. 5162 · Estimated share of α-pinene reacting with ozone near peak growth without added NO."). For longifolene they suggest that large alkoxy radicals rearrange instead of breaking apart and that its organic nitrates are less volatile [[3]](#ng "Ng et al. (2007) · pp. 5168–5169 · Proposed reasons for higher sesquiterpene yields with NO."). They offer both as possible causes and prove neither.

<a id="theory-2.4.2-p14"></a>
Chamber walls also take up vapor that could have joined the particles. For toluene, a model of that loss implied that measured yields were about 2 to 4 times too low [[4]](#zhang "Zhang et al. (2014) · p. 5805 · Modeled low bias in toluene yields from vapor lost to chamber walls.").

### When would more NO make more particle?

<a id="theory-2.4.2-p15"></a>
Longifolene shows that the sign can change. In our tree, moving one RO₂ from HO₂ to NO gives up a hydroperoxide. In return we get $\alpha$ of an organic nitrate and $1-\alpha$ of a carbonyl. With the absorbing mass held fixed, more NO raises the carbon yield only if that mixture holds more of its carbon in particles than the hydroperoxide did. Give each product its own $\xi$.

<a id="theory-2.4.2-eq4"></a>
[Equation 2.4.2.4](#theory-2.4.2-eq4) · More NO raises the carbon yield if and only if

$$
\begin{aligned}
&\alpha\,\xi_{\text{RONO}_2}+(1-\alpha)\,\xi_\text{carbonyl}\\
&\quad>\xi_\text{ROOH} .
\end{aligned}
$$

<a id="theory-2.4.2-p16"></a>
Our parcels have 0.2 × 0.5 = 0.10 on the left and 0.50 on the right, so more NO lowers the yield. Suppose the organic nitrate never evaporated. The left side would still reach only 0.20. Now put the organic nitrate back at $C^*=10$ µg m⁻³ and make the hydroperoxide more volatile instead, with $C^*=1000$ µg m⁻³. Its $\xi$ drops to 0.0099, below 0.10, and the sign flips. The carbon yield becomes 0.028 in A and 0.082 in B. That is the dashed line in the figure. With our other inputs fixed, the carbon yield switches when the hydroperoxide’s $C^*$ passes 90 µg m⁻³. The mass yield switches a little earlier, near 77 µg m⁻³, because an organic nitrate molecule is heavier.

<a id="theory-2.4.2-p17"></a>
That case tests the rule. It does not describe real hydroperoxides. The estimates we read above make the hydroperoxide the less volatile of the two, and with them more NO still lowers the yield. The sign can also flip from the left side of [Equation 2.4.2.4](#theory-2.4.2-eq4). If the carbonyl, or something it later became, also had $\xi=0.5$, both parcels would reach 0.50. Hold it any better and B leads. The causes proposed for longifolene act on this side.

<a id="theory-2.4.2-p18"></a>
A yield is also not an amount. We made both parcels lose 1.00 ppb. In real air NO can also change how much OH there is, and so how much vapor reacts. At low NO, adding NO [turns more HO₂ back into OH](ozone-chemistry.md#theory-2.3.2-eq1). At high NOₓ, more of it lowers OH [[1]](#sp "Seinfeld & Pandis (2016) · §6.3.2, p. 184, Eq. 6.16 · OH falls as NO₂ rises in the high-NOₓ limit."). So the amount that reacts can move either way. With our first set of yields and the same absorbing mass, B would match the particle carbon in A if 2.33 times as much of its vapor reacted.

### What changes in cleaner air?

<a id="theory-2.4.2-p19"></a>
Return to $C^*=10$ µg m⁻³ for both products and lower the absorbing organic mass from 10 to 1 µg m⁻³. The chemistry and every product count stay the same. Now $\xi=1/11$, and the carbon yield falls to 0.076 in A and 0.033 in B. The same reactions make less than a fifth of the particle carbon because the products have less liquid to dissolve in.

<a id="theory-2.4.2-p20"></a>
That result leans on an approximation. We held $C_\text{OA}$ fixed, but the products that enter the particles are organic liquid too. Suppose the starting mass never evaporates and everything that joins it helps to absorb more. Starting from 10 µg m⁻³, the new mass rises from 3.22 to 3.73 µg m⁻³ in A and from 1.47 to 1.57 in B. Starting from 1 µg m⁻³, it rises from 0.59 to **1.13** in A and from 0.27 to 0.35 in B. The fixed value is a fair shortcut only when the new mass is small beside what was there. In clean air it missed almost half the answer for A. At equal starting mass, A still has more than B.

<details class="theory-proof">
<summary>Show full derivation · The switch and the feedback (Equations 2.4.2.5 and 2.4.2.6)</summary>

<a id="theory-2.4.2-p21"></a>
Write the carbon yield with a separate $\xi$ for each product and collect the terms in $f$.

<a id="theory-2.4.2-eq5" tabindex="-1"></a>
[Equation 2.4.2.5](#theory-2.4.2-eq5) · Carbon yield as a straight line in $f$

$$
\begin{aligned}
&\text{carbon yield}=\xi_\text{ROOH}\\
&\quad+f\bigl[\alpha\,\xi_{\text{RONO}_2}\\
&\qquad+(1-\alpha)\,\xi_\text{carbonyl}\\
&\qquad-\xi_\text{ROOH}\bigr].
\end{aligned}
$$

<a id="theory-2.4.2-p22"></a>
At fixed absorbing mass the bracket is constant, and its sign is the condition in [Equation 2.4.2.4](#theory-2.4.2-eq4). More NO raises $f$, so a positive bracket raises the yield. With both $\xi$ equal and the carbonyl in the gas, the bracket is $-(1-\alpha)\xi$. That is negative for any $\alpha$ below one. For mass, multiply each $\xi$ by the molar mass of its product. The organic nitrate is heavier, so with equal $\xi$ the mass yield would begin to rise once $\alpha$ passed 186.25/215.25, or 0.865.

<a id="theory-2.4.2-p23"></a>
Now let the new material absorb. Let $Q$ be the total mass of hydroperoxide and organic nitrate made, in gas and particles together, and $m$ the part in the particles, both in µg m⁻³. The starting mass $C_0$ does not evaporate. Put $C_0+m$ in place of $C_\text{OA}$ in [Equation 2.4.2.1](#theory-2.4.2-eq1).

<a id="theory-2.4.2-eq6" tabindex="-1"></a>
[Equation 2.4.2.6](#theory-2.4.2-eq6) · New mass that helps absorb itself

$$
\begin{aligned}
&m=Q\,\frac{C_0+m}{C_0+m+C^*},\\[4pt]
&m^2+(C_0+C^*-Q)\,m\\
&\quad-QC_0=0 .
\end{aligned}
$$

<a id="theory-2.4.2-p24"></a>
Parcel A makes $Q=6.44$ µg m⁻³ and B makes 2.93. The positive root gives 3.73 and 1.57 for $C_0=10$, and 1.13 and 0.35 for $C_0=1$. When $Q$ is small beside $C_0+C^*$, the root returns to $Q\,C_0/(C_0+C^*)$, our fixed value. Several products with different $C^*$ need one shared solution, as shown in [§I.4.3](../thermodynamics/organic-partitioning.md#theory-4.3.3).

</details>

<a id="theory-2.4.2-p25"></a>
Half of a product with $C^*=10$ µg m⁻³ stayed in the gas even with 10 µg m⁻³ of liquid to absorb it. Is there a product that hardly stays in the gas at all?

<a id="theory-2.4.3"></a>
## 2.4.3 Sulfur and nitrogen oxidation

<a id="theory-2.4.3-p1"></a>
Sulfur dioxide makes one, sulfuric acid. OH adds to it, O₂ takes a hydrogen away, and water joins what is left. The steps add up to [[1]](#sp "Seinfeld & Pandis (2016) · §6.13.1, p. 246 · Gas-phase steps from SO₂ and OH to H₂SO₄, returning HO₂.")

<a id="theory-2.4.3-eq1"></a>
[Equation 2.4.3.1](#theory-2.4.3-eq1) · One sulfuric acid per SO₂

$$
\begin{aligned}
&\text{SO}_2+\text{OH}+\text{O}_2+\text{H}_2\text{O}\\
&\quad\rightarrow\text{H}_2\text{SO}_4+\text{HO}_2 .
\end{aligned}
$$

<a id="theory-2.4.3-p2"></a>
There is no fork here. Every SO₂ that OH converts gives one H₂SO₄. Over particles that contain water, H₂SO₄ has so little vapor pressure that the amount left in the gas at equilibrium is negligible [[1]](#sp "Seinfeld & Pandis (2016) · §10.4.4, pp. 434–435 · Negligible gas-phase H₂SO₄ over particles that contain water."). Wherever there are particles to land on, its $\xi$ is close to one, however little organic mass they hold. Its mass yield is above one. The molar mass of H₂SO₄ is 98.07 g mol⁻¹ and that of SO₂ is 64.06, so each gram of SO₂ that reacts gives **1.53 g** of acid. The added mass is oxygen and hydrogen from the air. Water and ammonia that join the acid would add more. The sulfur count stays the same, as in [§1.3](../thermodynamics/elemental-budgets.md#theory-1.3.1-p1).

### Does a sure product make more particle?

<a id="theory-2.4.3-p3"></a>
Only if OH gets to the gas. SO₂ lasts about a week against OH at typical levels, and the ground takes it up in the meantime [[1]](#sp "Seinfeld & Pandis (2016) · §6.13.1, pp. 246–247 · Typical SO₂ lifetime against OH and its dry deposition."). Give our parcel invented lifetimes of 8 days against OH and 4 days against deposition, with no clouds. Let $b$ be the share of the lost SO₂ that OH converts, the $b$ of [§1.3](../thermodynamics/elemental-budgets.md#theory-1.3.1-p6), and let $t$ be the time in days since the SO₂ was released.

<a id="theory-2.4.3-eq2"></a>
[Equation 2.4.3.2](#theory-2.4.3-eq2) · Share of released SO₂ that has become H₂SO₄

$$
\begin{aligned}
b&=\frac{1/8}{1/8+1/4}=\frac13,\\
\text{share}&=b\left(1-e^{-3t/8}\right).
\end{aligned}
$$

<a id="theory-2.4.3-p4"></a>
After 12 h the share is only 5.7%. In the end one third has become H₂SO₄ and two thirds has deposited. Per gram of SO₂ *released*, that final third makes 0.51 g of acid. Per gram that *reacted with OH*, the figure is still 1.53. A yield means little until we know what it is divided by.

<a id="theory-2.4.3-p5"></a>
Now release one gram of an organic vapor beside one gram of SO₂. Give the organic an invented 4 h lifetime against OH, no other sink and the mass yield of parcel B. Count all the particle mass formed, even if it has since been deposited. After 12 h the organic has made 0.250 g and the SO₂ has made 0.087 g. The organic stops at 0.263 g. The acid passes it after 1.9 days and climbs toward 0.51 g. With the mass yield of parcel A the organic reaches 0.578 g, and the acid never catches up. A fast reaction decides who is ahead early. The yield and the competing sinks decide who is ahead in the end.

<a id="theory-2.4.3-p6"></a>
Suppose the SO₂ deposits in 1 day instead of 4. Deposition is now eight times as fast as OH, so the share that converts falls from 1/3 to 1/9, and each gram released makes 0.17 g of acid. Now the acid never catches the organic, even with the mass yield of parcel B. The chemistry did not change. A competing sink reached the gas first.

<a id="theory-2.4.3-p7"></a>
Our two sinks together give SO₂ a lifetime of 64 h. A review gives 19 ± 7 h in summer and 58 ± 20 h in winter for polluted air near the ground over the eastern United States [[5]](#kremser "Kremser et al. (2016) · §2.2, p. 8 · SO₂ lifetimes in the polluted boundary layer of the eastern USA, summarized from earlier work."). Our invented value fits the winter range and is about three times the summer one. These are lifetimes of SO₂ itself. They do not tell us how much of it became H₂SO₄.

### Why can nitric acid go back to the gas?

<a id="theory-2.4.3-p8"></a>
OH also turns NO₂ into nitric acid. Molecule for molecule, this runs about ten times as fast as its attack on SO₂ [[1]](#sp "Seinfeld & Pandis (2016) · §20.6.3, p. 879 · Relative rates of OH with NO₂ and SO₂."). Against OH alone, NO₂ lasts about a day in daytime [[1]](#sp "Seinfeld & Pandis (2016) · p. 192 · NO₂ lifetime against OH at 300 K and 10⁶ OH molecules per cubic centimeter."). [Sunlight splits it](actinic-flux.md#theory-2.2.3) much sooner, but most of it [soon forms again](ozone-chemistry.md#theory-2.3.1). At night, NO₃ opens another route to HNO₃ on wet particles [[1]](#sp "Seinfeld & Pandis (2016) · pp. 193–194 · N₂O₅ made from NO₃ and NO₂ reacts with water on particles to give HNO₃."). Yet a fast supply does not keep HNO₃ in a particle. With ammonia it can form ammonium nitrate, and that step runs both ways.

<a id="theory-2.4.3-eq3"></a>
[Equation 2.4.3.3](#theory-2.4.3-eq3) · A fast product that can return

$$
\begin{aligned}
\text{NO}_2+\text{OH}+\text{M}&\rightarrow\text{HNO}_3+\text{M},\\
\text{NH}_3+\text{HNO}_3&\rightleftharpoons\text{NH}_4\text{NO}_3 .
\end{aligned}
$$

<a id="theory-2.4.3-p9"></a>
As in §2.3, M is any air molecule that carries off energy. Three conditions decide how much HNO₃ the particles keep this way. The first is temperature. In one calculation at 30% relative humidity, air with 7 µg m⁻³ of NH₃ and 26.5 µg m⁻³ of HNO₃ has about 33 µg m⁻³ of ammonium nitrate in particles at 0 °C and none by 29 °C [[1]](#sp "Seinfeld & Pandis (2016) · pp. 430–431, Eq. 10.87 and Fig. 10.20 · Calculated ammonium nitrate against temperature, read from the graph."). The second is humidity, and more of it favors the particle [[1]](#sp "Seinfeld & Pandis (2016) · pp. 433 and 435, Fig. 10.22 · Calculated ammonium nitrate rises with relative humidity."). The third is ammonia. Sulfuric acid takes ammonia first, and only the ammonia left over can hold HNO₃ as ammonium nitrate [[1]](#sp "Seinfeld & Pandis (2016) · pp. 435–436 · Ammonia left after sulfate is available to form ammonium nitrate."). HNO₃ that stays in the gas deposits quickly [[1]](#sp "Seinfeld & Pandis (2016) · p. 833, Table 19.1 · Typical HNO₃ deposition velocity over land."). So NO₂ can supply HNO₃ quickly and still leave little of it in particles.

> Start with the gas that reacts, then follow its atoms. Ask what share met each oxidant or sink, how many molecules of each product formed, how much mass each gained and what share of it is in the particles. In our two parcels the same 1.00 ppb of vapor reacted. More NO made more carbonyl, which stays in the gas, so the carbon yield fell from 0.42 to 0.18. Make the hydroperoxide volatile enough and the same NO raises the yield. Without clouds, sulfuric acid forms slowly, and it stays in the particle. Nitric acid forms faster and may leave again. A fast loss does not make a gas a strong precursor. Its products must also stay in the particles.

<a id="theory-2.4.3-p10"></a>
These yields describe material that has joined particles already present. They do not say how many particles there are or whether new ones form. Look once more at the SO₂. Two thirds of it was deposited before OH reached it. What if the air passes through a cloud first? [Section 2.5](aqueous-chemistry.md#theory-2.5) follows SO₂ into the droplets.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). Pp. 192–194, §6.3.2, p. 184, Eq. 6.16, §6.10, pp. 215–216, 220, 223, 225, 227 and 229, p. 232, Table 6.8, p. 235, §6.11.2, p. 242, pp. 244–245, Fig. 6.26, §6.13.1, pp. 246–247, pp. 430–431, Eq. 10.87 and Fig. 10.20, §10.4.4, pp. 433–436 and Fig. 10.22, p. 576, §14.1.2, p. 580, pp. 584–585, Eqs. 14.6 and 14.11, p. 590, Eqs. 14.41–14.43, p. 833, Table 19.1, and §20.6.3, p. 879. Return to [bonds and oxidants](#theory-2.4.1-p1), [α-pinene and its lifetimes](#theory-2.4.1-p2), [the fates of RO₂](#theory-2.4.1-p4), [the limits of the tree](#theory-2.4.1-p12), [the share in particles](#theory-2.4.2-p2), [mass yield](#theory-2.4.2-p5), [yield and amount](#theory-2.4.2-p18), [sulfuric acid](#theory-2.4.3-p1), [its low vapor pressure](#theory-2.4.3-p2), [the SO₂ lifetime](#theory-2.4.3-p3), [nitric acid](#theory-2.4.3-p8) or [ammonium nitrate](#theory-2.4.3-p9).

<a id="capouet"></a>
[2] M. Capouet and J.-F. Müller (2006). “A group contribution method for estimating the vapour pressures of α-pinene oxidation products.” *Atmospheric Chemistry and Physics* 6, 1455–1467. [doi:10.5194/acp-6-1455-2006](https://doi.org/10.5194/acp-6-1455-2006). P. 1464, Fig. 7. Return to [real volatilities](#theory-2.4.2-p4).

<a id="ng"></a>
[3] N. L. Ng et al. (2007). “Effect of NOₓ level on secondary organic aerosol (SOA) formation from the photooxidation of terpenes.” *Atmospheric Chemistry and Physics* 7, 5159–5174. [doi:10.5194/acp-7-5159-2007](https://doi.org/10.5194/acp-7-5159-2007). Pp. 5162–5163, Tables 2 and 3, and pp. 5168–5169. Return to [the matched runs](#theory-2.4.2-p12) or [their limits](#theory-2.4.2-p13).

<a id="zhang"></a>
[4] Xuan Zhang et al. (2014). “Influence of vapor wall loss in laboratory chambers on yields of secondary organic aerosol.” *Proceedings of the National Academy of Sciences* 111, 5802–5807. [doi:10.1073/pnas.1404727111](https://doi.org/10.1073/pnas.1404727111). P. 5805. Return to [vapor lost to walls](#theory-2.4.2-p14).

<a id="kremser"></a>
[5] Stefanie Kremser et al. (2016). “Stratospheric aerosol—Observations, processes, and impact on climate.” *Reviews of Geophysics* 54, 278–335. [doi:10.1002/2015RG000511](https://doi.org/10.1002/2015RG000511). §2.2, article p. 8. Return to [measured SO₂ lifetimes](#theory-2.4.3-p7).

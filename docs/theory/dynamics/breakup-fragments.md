---
theorySection: true
theorySymbols:
  D: diameter@theory-5.5.1-p1
  m: local-drop-mass@theory-5.5.1-p4
  n: number-spectrum@theory-5.5.1-p4
  t: local-time@theory-5.5.1-p4
  B: local-breakup-rate@theory-5.5.1-p4
  b: local-daughter-density@theory-5.5.1-p4
  Y: local-yield@theory-5.5.1-p6
  f: local-particle-property@theory-5.5.2-p1
  N: number-concentration@theory-5.5.2-p14
  θ: local-mean-cuts@theory-5.5.2-p13
  i: bin-index@theory-5.5.2-p11
  k: local-droplets-in-class@theory-5.5.2-p11
  x: local-cutoff-share@theory-5.5.3-p5
  y: local-running-cutoff@theory-5.5.3-p7
  W: local-seen-water@theory-5.5.3-p5
description: Follow a bursting water drop to see why breakup raises the particle count without adding material, and why the count depends on the smallest fragment an instrument can see.
---

# 5.5 Breakup and fragment distributions

<a id="theory-5.5"></a>
<a id="theory-5.5-fig1"></a>
![One water drop 6.5 mm wide on the left becomes 160 droplets on the right, drawn to the same scale. Three remnants wider than 3 mm stand among many small droplets. The water is the same on both sides, and droplets narrower than 0.1 mm are not shown.](../../images/breakup-fragments/toc.svg)

<a id="theory-5.5-p1"></a>
A water drop 6.5 mm wide floats on a rising stream of air. Half of such drops burst within 44 seconds, and each leaves about 160 droplets. No water was added. The count rose because **breakup** divides the same material into more pieces. Is 160 the true number? No. It is the number wider than 0.1 mm, the smallest that could be counted. Count only droplets wider than 1 mm and there are 18.5 on average. The water is a steadier guide. The five largest pieces hold an estimated three quarters of the counted water, and the hundred smallest hold almost none. A rising count alone does not prove breakup. Think of the [dust lifted from a floor](surface-reservoirs.md#theory-5.4.3) without breaking a grain. Look for two more signs. The large particles disappear, and their material turns up in smaller pieces. Ask also how small a piece the instrument can see. Few of these droplets are large enough to burst again. In other materials the pieces may keep breaking. They become too small to see in the end, so even a fine instrument first sees more of them and later fewer.

## Knowledge graph

<a id="theory-5.5-fig2"></a>
![Concept map. A parent drop 6.5 mm wide, half of which burst within 44 seconds, is removed once and bursts into fragments. The fragments panel has four rows. All droplets wider than 0.1 mm number 160 and hold all of the counted water. Those wider than 0.2 mm number 75 with an estimated 99.9 percent, wider than 1 mm 18.5 with 95 percent, and wider than 2 mm 5.1 with 78 percent. A note says that droplets narrower than 0.1 mm are made but not counted. Below, a bar marked each burst of a parent sends out three arrows. It raises the full count, as one drop becomes many. It keeps all the water, which is unchanged in the pieces together. It uses up large drops, one per burst. The three lead to a last panel that asks what raised the count. In breakup large drops vanish into smaller pieces. With new or growing particles the large drops stay. If pieces keep breaking, the seen count can later fall.](../../images/breakup-fragments/graph.svg)

<a id="theory-5.5-p2"></a>
Start at the parent drop. A burst removes it once and puts all of its fragments in its place. Each row of the fragments panel raises the **cutoff**, the smallest droplet counted. Compare how fast the two columns shrink. The last column is a share of the water in all droplets wider than 0.1 mm. It is an estimate, because the droplets were counted in broad size classes, and Section 5.5.3 gives the ranges. Now follow the three arrows. Each burst raises the count of all the pieces, keeps the water and uses up one large drop. The last panel puts these signs to use. To blame breakup for a higher count, you need missing large drops and their water in smaller pieces, some of them perhaps too small to be counted.

<a id="theory-5.5.1"></a>
## 5.5.1 Parent loss and daughter yield

<a id="theory-5.5.1-p1"></a>
How long does a drop last, and what does it leave? Komabayasi and coworkers floated single drops of distilled water in a vertical wind tunnel, ten for each diameter $D$, and timed each one until it burst. A large floating drop is flattened, so $D$ is the diameter of a sphere of the same volume. Dyed filter paper around the drop caught the droplets [[1]](#komabayasi "Komabayasi et al. (1964) · pp. 331–334, Figs. 1 and 5 · Wind tunnel, stopwatch timing, dyed paper and survival of ten drops of each size at 19.1 °C.").

**Drops floating in a wind tunnel.** Over this range the breakup rate rises 14-fold. The number of droplets rises less than threefold and levels off.

| Drop diameter | Half had burst after | Breakup rate (s⁻¹) | Droplets wider than 0.1 mm |
| --- | ---: | ---: | ---: |
| 5.5 mm | 190 s | 0.0036 | 61 |
| 6.0 mm | 92 s | 0.0075 | 144 |
| 6.5 mm | 44 s | 0.016 | 160 |
| 7.0 mm | 13.5 s | 0.051 | 168 |

<a id="theory-5.5.1-p2"></a>
The half-lives are for 19 °C. The droplet numbers are averages over 19 °C and 0 °C and over 10 to 20 bursts of each size [[1]](#komabayasi "Komabayasi et al. (1964) · Table 1(a) and (b), p. 334, and Table 2, pp. 335–336 · Half-lives and cumulative droplet numbers."). The **breakup rate** is the chance per second that a drop bursts. We get it by dividing $\ln2$ by the half-life. This assumes that a drop is as likely to burst in its second minute as in its first. At such a constant rate $B$, the share still whole after a time $t$ is $e^{-Bt}$. Ten drops fix a rate only roughly. Near 0 °C the 6 mm drops lasted longer, with a half-life of 235 s, but the 6.5 mm drops lasted less long, 32 s. Take each rate as a rough size.

<a id="theory-5.5.1-p4"></a>
A burst conserves mass, so from here on sort the drops by mass $m$ instead of diameter. Mass goes with the cube of the diameter, so half the diameter means one eighth of the mass. A 6.5 mm drop is 0.14 g. Let breakup be the only process, so that no drops collide, evaporate, settle out or arrive. Let $n_m(m)$ be the number of drops per cubic metre of air and per kilogram of drop mass, a [number density](../properties/size-distributions.md), at time $t$. Each drop bursts at the breakup rate $B(m)$. We also need to know which pieces a parent of mass $m'$ leaves. The **daughter distribution** $b(m\,|\,m')$ says so. On average, $b(m\,|\,m')\,dm$ pieces have a mass between $m$ and $m+dm$, so $b$ is a number per kilogram of daughter mass [[2]](#gabriel "Gabriel & Salvarani (2016) · Eqs. 2–3, pp. 1–2 · Fragmentation operator and the mass condition on its kernel. Their kernel is our B times b.").

<a id="theory-5.5.1-eq1"></a>
[Equation 5.5.1.1](#theory-5.5.1-eq1) · Loss of parents and gain of daughters

$$
\frac{\partial n_m(m)}{\partial t}=-B(m)\,n_m(m)+\int_m^\infty B(m')\,b(m\,|\,m')\,n_m(m')\,dm'.
$$

<a id="theory-5.5.1-p5"></a>
The first term removes each parent once. The second adds daughters from every heavier parent. If a large remnant survives the burst, it is one of the daughters, not a parent that was never lost.

<a id="theory-5.5.1-p6"></a>
Two sums keep $b$ honest. Added over all daughter masses, it gives the **yield** $Y$, the number of pieces per burst. Weighted by mass, it must give back the parent. A 6.5 mm drop leaves 18.5 droplets wider than 1 mm and 5.1 wider than 2 mm, so $b$ added over the sizes between gives 13.4 pieces. The 160 droplets of the table are a lower limit for $Y$, because smaller ones went uncounted.

<a id="theory-5.5.1-eq2"></a>
[Equation 5.5.1.2](#theory-5.5.1-eq2) · Pieces and material from one parent

$$
\int_0^{m'}b(m\,|\,m')\,dm=Y(m'),
\qquad
\int_0^{m'}m\,b(m\,|\,m')\,dm=m'.
$$

<a id="theory-5.5.1-p7"></a>
So $b$ adds up to the number of daughters, not to one. If you scale it like a probability, you lose every piece but one from each burst.

### When does one rate per size fail?

<a id="theory-5.5.1-p8"></a>
One rate per size assumes that a drop has no memory. The timed drops did have one. The authors found that the chance of bursting generally grew the longer a drop had floated, and suggest that particles from the air collecting on it may be the reason. The effect was weakest for drops of 6 to 7 mm and strongest at 5.5 mm and below. At a constant rate, $1-e^{-0.0036\times100}=0.3$, so about three of the ten 5.5 mm drops should have burst within 100 s. In the published plot the first one burst at about 105 s [[1]](#komabayasi "Komabayasi et al. (1964) · Fig. 5(b) and text, pp. 333–334 · Survival curves generally steepen with time. The authors suggest contamination by aerosol. On pp. 337–338 they warn that the tunnel may shake smaller drops and that results below 5.5 mm are unsafe."). If age matters, $B$ needs the drop’s age as well as its size.

<a id="theory-5.5.1-p9"></a>
A drop can also break because another one hits it. The rate then belongs to a pair, so doubling the number of drops makes four times as many collisions. In rain this route is thought to matter more, because collisions break most drops before they grow large enough to burst on their own [[3]](#emersic "Emersic & Connolly (2011) · §1, p. 10206 · Spontaneous breakup is considered less influential because large drops seldom form without earlier collisional breakup."). Then $m'$ is the combined mass of the two, both parents are removed, and the count rises by the pieces minus two. From here on we follow drops that break alone.

<a id="theory-5.5.2"></a>
## 5.5.2 Number and material moments

<a id="theory-5.5.2-p1"></a>
What does a burst do to the totals? Give a drop of mass $m$ any property $f(m)$. Use $f=1$ to count drops and $f=m$ to add up their water. Such totals over all sizes are the [**moments** of the distribution](../properties/modes-moments.md#theory-3.2.1). Multiply Equation 5.5.1.1 by $f$ and integrate over all masses.

<a id="theory-5.5.2-eq1"></a>
[Equation 5.5.2.1](#theory-5.5.2-eq1) · Change of any total under breakup

$$
\frac{d}{dt}\int_0^\infty f(m)\,n_m(m)\,dm
=\int_0^\infty B(m')\,n_m(m')\left[\int_0^{m'}f(m)\,b(m\,|\,m')\,dm-f(m')\right]dm'.
$$

<a id="theory-5.5.2-p2"></a>
The bracket is what the daughters have minus what the parent had. For the count it is $Y-1$, always positive when a drop splits. For the water it is zero, by Equation 5.5.1.2, whatever the rate and whatever the sizes of the pieces.

<details class="theory-proof">
<summary>Show full derivation · Collecting the terms of one parent</summary>

<a id="theory-5.5.2-p3"></a>
The gain adds, for each daughter mass $m$, over all heavier parents $m'$. Swap the order and add, for each parent $m'$, over all lighter daughters $m$. Both cover the same pairs with $m<m'$.

<a id="theory-5.5.2-eq2" tabindex="-1"></a>
[Equation 5.5.2.2](#theory-5.5.2-eq2)

$$
\int_0^\infty f(m)\int_m^\infty B(m')\,b(m\,|\,m')\,n_m(m')\,dm'\,dm
=\int_0^\infty B(m')\,n_m(m')\int_0^{m'}f(m)\,b(m\,|\,m')\,dm\,dm'.
$$

<a id="theory-5.5.2-p4"></a>
Rename $m$ as $m'$ in the loss term and subtract it to get Equation 5.5.2.1. The swap assumes that both integrals are finite and that no drop reaches zero mass.

</details>

<a id="theory-5.5.2-p15"></a>
What does a counter with a cutoff see? The **counted yield** $Y_\text{c}$ is the average number of pieces per burst above the cutoff. It is the integral of $b$ from the mass at the cutoff up to $m'$. Put $f=1$ above the cutoff and $f=0$ below it in Equation 5.5.2.1, and each burst changes the seen count by $Y_\text{c}-1$ if the parent was counted too. A 6.5 mm drop has $Y_\text{c}=160$ above 0.1 mm and 18.5 above 1 mm, a gain of 159 or 17.5. Above 4 mm it has only $Y_\text{c}=0.8$, so there the count falls from the first burst.

<a id="theory-5.5.2-p14"></a>
Put numbers in. Let a cubic metre of air hold $N_0$ drops of one size, wider than the cutoff. Suppose that their fragments do not burst again, evaporate or leave the air. After a time $t$ a share $e^{-Bt}$ is still whole, and each of the others has left $Y_\text{c}$ counted pieces.

<a id="theory-5.5.2-eq3"></a>
[Equation 5.5.2.3](#theory-5.5.2-eq3) · Seen count after single bursts

$$
N_\text{seen}=N_0\left[e^{-Bt}+\left(1-e^{-Bt}\right)Y_\text{c}\right].
$$

<a id="theory-5.5.2-p16"></a>
Take ten drops of 6.5 mm, or 1.4 g of water. After 20 s, $e^{-Bt}=0.73$ and the count above 0.1 mm is 440. After 44 s half have burst, and it is $5+5\times160=805$. Above 1 mm it is only $5+5\times18.5\approx98$, although those 98 drops still hold 98% of the counted water. All of the pieces together hold 1.4 g, as before.

<a id="theory-5.5.2-p5"></a>
Do the measured droplets add up to the parent? The published table groups them into broad classes, from 0.1 to 0.2 mm, 0.2 to 1 mm and then every millimetre. Take the 6.5 mm drop. It left 2.8 droplets wider than 3 mm and 0.8 wider than 4 mm, so 2.0 lie between. Give each the middle diameter, 3.5 mm, and they hold $2.0\times(3.5/6.5)^3=0.31$ of the parent’s water. All of the classes together hold 97%. For the other parents in our table it is 86 to 100%. The paper also lists a 5 mm parent, which reaches only 70%. We leave it out because the authors distrust their results below 5.5 mm [[1]](#komabayasi "Komabayasi et al. (1964) · pp. 337–338 · It is unsafe to treat results below 5.5 mm as natural breaking."). The check is loose. Put every droplet at the bottom or the top of its class and the sum runs from 55 to 172%.

<a id="theory-5.5.2-fig1"></a>
![Paired bars for the fragments of a 6.5 mm drop in seven size classes. The two classes below 1 mm hold 53 and 35 percent of the droplets but 0.1 and 5 percent of the water. The classes above 2 mm hold 3 percent of the droplets and 78 percent of the water.](../../images/breakup-fragments/shares.svg)

<a id="theory-5.5.2-p6"></a>
[**Figure 5.5.2.1.**](#theory-5.5.2-fig1) What a burst 6.5 mm drop leaves. Droplets narrower than 1 mm make up 88% of the count and hold 5% of the water. The few remnants wider than 2 mm hold 78%. Shares are of the counted water and use the middle of each class. The first two classes are narrower than the rest, so compare the bars in pairs. The table does not say where in its class each droplet lies, so from the table alone the large remnants could hold as little as 45% or as much as 96%. The paper also plots counts in steps of 0.2 mm [[1]](#komabayasi "Komabayasi et al. (1964) · Fig. 7(b), p. 335 · Droplets from 6.5 mm drops in 0.2 mm steps at 19.1 and 0 °C.").

<details class="theory-proof">
<summary>Show a worked check · Water and surface from the droplet table</summary>

<a id="theory-5.5.2-p11"></a>
The code turns the published table into droplets per class and adds up their volume and surface relative to the parent. For $k_i$ droplets of diameter $D_i$ in class $i$, from a parent of diameter $D_0$, these are the sums below, with a power of 3 for volume and 2 for surface.

<a id="theory-5.5.2-eq4" tabindex="-1"></a>
[Equation 5.5.2.4](#theory-5.5.2-eq4)

$$
\text{total relative to the parent}=\sum_i k_i\left(\frac{D_i}{D_0}\right)^{3\ \text{or}\ 2}.
$$

```python
import numpy as np

edge = np.array([0.1, 0.2, 1, 2, 3, 4, 5, 6])         # mm
wider = {                                             # droplets per burst
    5.5: [61.0, 30.5, 7.7, 3.8, 1.5, 0.5, 0, 0],      # wider than each edge
    6.0: [144, 67.0, 15.0, 4.6, 1.8, 0.7, 0.2, 0],
    6.5: [160, 75.0, 18.5, 5.1, 2.8, 0.8, 0.2, 0],
    7.0: [168, 74.0, 18.5, 5.6, 3.2, 1.1, 0.3, 0],
}
low, high = edge[:-1], edge[1:]                       # edges of each class
middle = (low + high) / 2
large = low >= 2                                      # classes above 2 mm

def show(value, one, other):
    return f"{value:.2f} ({min(one, other):.2f}-{max(one, other):.2f})"

print("parent  water             in >2 mm          surface")
for parent, seen in wider.items():
    count = -np.diff(seen)                            # droplets in each class
    def total(size, power):                           # relative to the parent
        return np.sum(count * (size / parent) ** power)
    def share(big, small):                            # water in large classes
        part = count * np.where(large, big, small) ** 3
        return part[large].sum() / part.sum()
    print(f"{parent} mm ",
          show(*(total(size, 3) for size in (middle, low, high))), "",
          show(share(middle, middle), share(low, high), share(high, low)), "",
          show(*(total(size, 2) for size in (middle, low, high))))
```

```text
parent  water             in >2 mm          surface
5.5 mm  0.86 (0.49-1.46)  0.87 (0.59-0.98)  1.80 (1.04-2.94)
6.0 mm  1.00 (0.56-1.79)  0.78 (0.45-0.96)  2.53 (1.32-4.42)
6.5 mm  0.97 (0.55-1.72)  0.78 (0.45-0.96)  2.59 (1.38-4.46)
7.0 mm  0.89 (0.52-1.53)  0.82 (0.51-0.96)  2.39 (1.32-4.02)
```

<a id="theory-5.5.2-p12"></a>
The column “in >2 mm” is a share of the counted water. Water and surface are relative to the parent. Each entry uses the middle of the classes. For water and surface, the range in brackets puts every droplet at the lower or the upper edge of its class. For the share, it puts the classes above 2 mm at one edge and the rest at the other. The pieces of a 6.5 mm drop together have 2.6 times its surface. They also evaporate faster in dry air, though not by that same factor. The finest droplets go first, because each has the most surface for its volume.

</details>

### How fast does the count grow?

<a id="theory-5.5.2-p8"></a>
Take the simplest breakup model. Picture a particle as a stick whose length is its mass, and let cuts fall on it anywhere with equal chance. A piece twice as long is then cut twice as often, and each cut makes two pieces.

<a id="theory-5.5.2-p13"></a>
In symbols, $B=B_0\,m/m_0$ and $b=2/m'$, where $B_0$ is the rate for the starting mass $m_0$. Integrate this $b$ and you find two daughters that add up to $m'$ [[2]](#gabriel "Gabriel & Salvarani (2016) · Eqs. 3, 5 and 7, pp. 2–3 · Power-law rate and the uniform kernel with two daughters. Their kernel is our B times b."). Start with $N_0$ equal particles in each cubic metre, and let $N$ be the number of pieces there later. Follow one starting particle and all of its pieces. By time $t$ they have been cut $\theta=B_0t$ times on average.

<a id="theory-5.5.2-eq5"></a>
[Equation 5.5.2.5](#theory-5.5.2-eq5) · Count under random cuts

$$
\frac{N}{N_0}=1+\theta,
\qquad
\frac{\text{particles never cut}}{N_0}=e^{-\theta}.
$$

<a id="theory-5.5.2-p9"></a>
Each cut adds one piece, and cuts arrive at a steady pace because the total length of stick never changes. Equation 5.5.2.1 agrees. With $f=1$ and $Y=2$ the count rises by $B_0N_0$ per second. The count doubles by $\theta=1$, when 37% of the starting particles are still whole. This is a model, not the water drops above. Their rate rose 14-fold while their mass only doubled.

<a id="theory-5.5.3"></a>
## 5.5.3 Unresolved fines and size boundaries

<a id="theory-5.5.3-p1"></a>
Go back to the 6.5 mm drop. How many droplets did its burst really make? Move the cutoff and watch the count.

**Droplets from one 6.5 mm drop, on average.** The count keeps climbing as the cutoff shrinks, while the last step adds almost no water. In brackets is the range that the broad classes of the table allow.

| Counted if wider than | Droplets | Share of the counted water |
| --- | ---: | ---: |
| 2 mm | 5.1 | 78% (45–96%) |
| 1 mm | 18.5 | 95% (72–99.9%) |
| 0.2 mm | 75 | 99.9% (99.5–100%) |
| 0.1 mm | 160 | 100% |

<a id="theory-5.5.3-p2"></a>
Halving the cutoff from 0.2 to 0.1 mm more than doubles the count and adds 0.1% to the water. Nothing suggests that the count is close to its final value. Below 0.1 mm the paper method missed droplets, as the authors say [[1]](#komabayasi "Komabayasi et al. (1964) · p. 338 · Droplets smaller than 100 µm could not be counted completely.").

<a id="theory-5.5.3-p3"></a>
The missing water cannot tell us how many droplets were missed. One hundredth of the parent’s water would make 22,000 droplets of 0.05 mm, and the classes above cannot rule out a gap of that size. So always report a count with its cutoff, as in “160 droplets wider than 0.1 mm”.

<a id="theory-5.5.3-p4"></a>
One burst is the easy case. Few fragments of a water drop are large enough to burst again on their own. Now return to the sticks, where pieces of every size keep breaking. Each piece ends up below the cutoff sooner or later, so the seen count can fall although nothing has been lost. If breakup stops at a size above the cutoff, the seen count levels off instead.

<a id="theory-5.5.3-p5"></a>
Let $x$ be the cutoff as a share of the starting mass, between 0 and 1. A cutoff above the starting mass sees nothing. A cutoff diameter $D_c$ on starting particles of diameter $D_0$ gives $x=(D_c/D_0)^3$, so a cutoff at 22% of the diameter is $x=0.01$. $N_{>x}$ is the seen count for this cutoff, again per air volume, and $W_x$ is their share of all the material, seen or not.

<a id="theory-5.5.3-eq1"></a>
[Equation 5.5.3.1](#theory-5.5.3-eq1) · Count and material above a cutoff, random cuts

$$
\frac{N_{>x}}{N_0}=e^{-x\theta}\left[1+\theta(1-x)\right],
\qquad
W_x=e^{-x\theta}\left[1+x\theta(1-x)\right].
$$

<a id="theory-5.5.3-p23"></a>
Why two factors? The rate is proportional to length, so each stretch of stick is cut at its own steady rate, whatever happened elsewhere. The chance that a stretch as long as the cutoff has no cut in it is $e^{-x\theta}$. The bracket counts the places where such a piece can begin, which are the left end of the stick and every cut that is not too close to the right end. At first new cuts add places. Later nearly every stretch has a cut in it, and the count falls.

<details class="theory-proof">
<summary>Show full derivation · Counting long pieces of a cut stick</summary>

<a id="theory-5.5.3-p6"></a>
Give the stick length one. Cuts fall on it at random with a mean of $\theta$ per unit length, so a stretch of length $x$ has no cut with probability $e^{-x\theta}$. A piece longer than $x$ begins either at the left end of the stick, or at a cut that lies in the first $1-x$ of the length, and is followed by a stretch $x$ with no cut. There is one left end and there are $\theta(1-x)$ such cuts on average. That gives $N_{>x}$.

<a id="theory-5.5.3-p7"></a>
For the material, note that $N_{>x}$ counts from the longest piece down, so its slope is negative and $-dN_{>x}/dx$ is the number of cut pieces per unit length of piece. Multiply by the length and integrate by parts from $x$ to 1. Then add the $N_0e^{-\theta}$ sticks never cut, each of length 1. They cancel the end term, because $N_{>x}$ falls to that same number as $x$ approaches 1. Let $y$ be the cutoff as it runs from $x$ to 1.

<a id="theory-5.5.3-eq2" tabindex="-1"></a>
[Equation 5.5.3.2](#theory-5.5.3-eq2)

$$
\begin{aligned}
-\frac{1}{N_0}\frac{dN_{>x}}{dx}&=e^{-x\theta}\left[2\theta+\theta^2(1-x)\right],\\
W_x&=x\frac{N_{>x}}{N_0}+\int_x^1\frac{N_{>y}}{N_0}\,dy
=x\frac{N_{>x}}{N_0}+(1-x)e^{-x\theta}.
\end{aligned}
$$

<a id="theory-5.5.3-p8"></a>
The integral follows because $(1-y)e^{-y\theta}$ has the derivative $-N_{>y}/N_0$. The first line, together with the $e^{-\theta}$ sticks of length 1 that were never cut, is the known solution of Equation 5.5.1.1 for this model [[4]](#kaur "Kaur et al. (2017) · Eq. 4.7, p. 12 · Exact solution for uniform binary breakup of equal particles, credited to Ziff and McGrady (1985)."). At $x=0$ the two results give $1+\theta$ pieces and all of the material.

</details>

<a id="theory-5.5.3-p10"></a>
The count goes wrong first. After ten cuts with $x=0.01$, the count is 10% low and the material only 0.6% low. After many cuts, the share of pieces missed is about $x\theta$ and the share of material missed about $(x\theta)^2/2$, as long as $x\theta$ is small. A material total that is right to 1% is therefore no proof of the count.

<a id="theory-5.5.3-fig1"></a>
![Two panels against the mean number of cuts per starting particle, from 0 to 300. On the left the true count rises in a straight line while the count seen above a cutoff of one percent of the starting mass rises to 37 at 99 cuts and then falls to 15 at 300. On the right the seen material starts at 100 percent, is 74 percent at 99 cuts and 20 percent at 300, while the true amount stays at 100 percent.](../../images/breakup-fragments/cutoff.svg)

<a id="theory-5.5.3-p9"></a>
[**Figure 5.5.3.1.**](#theory-5.5.3-fig1) The random-cut model, not the wind-tunnel drops, with a counter that misses pieces lighter than 1% of the starting mass. The seen count peaks at 37 when there are really 100 pieces, and then falls while breakup continues. At the peak a quarter of the material has already slipped below the cutoff.

<a id="theory-5.5.3-p16"></a>
In this model, for any small cutoff, the seen count peaks after about $1/x$ cuts per starting particle, when the average piece has shrunk to the cutoff. About $0.37/x$ pieces are seen then. Suppose that compact 1 mm clumps followed this model, with a cutoff of 0.1 mm, so $x=0.001$. The peak would come after 1000 cuts, with 370 pieces seen. If a whole clump broke at $B_0=0.1$ s⁻¹, that would take 2.8 hours.

<a id="theory-5.5.3-p17"></a>
A real burst does not look like random cutting. It makes at least 160 pieces in one event. Random cuts need 159 events with two pieces each, and Equation 5.5.3.1 gives the sizes they leave.

**Two breakups with the same water and the same count above 0.1 mm.** Random cutting leaves no large remnant.

| Pieces of a 6.5 mm drop | Measured burst | 159 random cuts |
| --- | ---: | ---: |
| Wider than 0.1 mm | 160 | 160 |
| Wider than 1 mm, $x=0.0036$ | 18.5 | 89 |
| Wider than 3 mm, $x=0.098$ | 2.8 | 0 |

<a id="theory-5.5.3-p22"></a>
The real burst leaves a few large remnants and many tiny droplets. The count and the water cannot tell these two histories apart, but the sizes of the pieces can. To learn what one burst leaves, measure the pieces of single bursts.

<details class="theory-proof">
<summary>Show a worked check · Cutting 4000 sticks at random</summary>

<a id="theory-5.5.3-p11"></a>
The code draws a random number of cuts for each stick, with mean $\theta$, and drops them anywhere along it. Expand Equation 5.5.3.1 for small $x\theta$ and many cuts to see the rule for the missed shares. Setting $dN_{>x}/d\theta=0$ gives the peak at $\theta=1/x-1/(1-x)$.

<a id="theory-5.5.3-eq3" tabindex="-1"></a>
[Equation 5.5.3.3](#theory-5.5.3-eq3)

$$
1-\frac{N_{>x}}{N}\approx1-e^{-x\theta}\approx x\theta,
\qquad
1-W_x\approx1-e^{-x\theta}(1+x\theta)\approx\frac{(x\theta)^2}{2}.
$$

```python
import numpy as np

rng = np.random.default_rng(55)
sticks, cutoff = 4000, 0.01                   # particles, share of their mass

print("cuts   all pieces    seen pieces      seen material")
for cuts in (1, 10, 99, 300):                 # mean number per particle
    pieces, seen, mass = 0, 0, 0.0
    for number in rng.poisson(cuts, sticks):
        ends = np.sort(np.r_[0, rng.random(number), 1])
        share = np.diff(ends)                 # mass of each piece
        assert np.isclose(share.sum(), 1)     # nothing gained or lost
        pieces += share.size
        seen += np.sum(share > cutoff)
        mass += share[share > cutoff].sum()
    fade = np.exp(-cutoff * cuts)
    count = fade * (1 + cuts * (1 - cutoff))             # Equation 5.5.3.1
    held = fade * (1 + cuts * cutoff * (1 - cutoff))
    print(f"{cuts:4d}  {pieces / sticks:6.2f} {1 + cuts:4d}"
          f"  {seen / sticks:6.2f} {count:6.2f}"
          f"  {mass / sticks:7.4f} {held:.4f}")
```

```text
cuts   all pieces    seen pieces      seen material
   1    2.01    2    1.98   1.97   0.9998 0.9999
  10   11.01   11    9.86   9.86   0.9944 0.9944
  99  100.18  100   36.75  36.79   0.7346 0.7358
 300  300.53  301   14.90  14.84   0.1984 0.1977
```

<a id="theory-5.5.3-p12"></a>
Each pair of columns gives the random result and then the formula. The code also checks that the pieces of every stick add up to one.

</details>

### What should a model do at its smallest size?

<a id="theory-5.5.3-p13"></a>
A model sorts particles into size classes, or bins, and the lower edge of the smallest bin is its cutoff. Fragments below that edge are its unresolved fines. If they are dropped, material vanishes. If they are placed in the smallest bin, one bin cannot keep both totals. Eight fragments with half the diameter of that bin’s drops have the water of one drop, so the bin can gain eight drops and create water, or gain one and lose seven pieces.

<a id="theory-5.5.3-p24"></a>
Keep the water of the fines in a separate account instead, and report it beside the results. Then lower the smallest size until that account is a small share of the water, say 1%. If you need a count, choose a size and lower the smallest bin until the count above that size stops changing. The total count may never settle. The [discrete breakup process](../../guide/processes/index.md#break-particles-into-smaller-pieces) keeps both the number and the mass of pieces that pass below its smallest bin. The random cuts above give an independent check.

### What changed the count?

<a id="theory-5.5.3-p14"></a>
Suppose a counter’s reading rises. Ask three questions, all above the same cutoff.

1. **Are large particles missing?** Count those near the parent size before and after. Unchanged material does not prove breakup. A spray that adds 159 droplets of 0.15 mm for every 6.5 mm drop raises the count 160-fold and the water by only 0.2%, but no large drop goes missing.
2. **Are enough of them missing?** If fragments do not break again, divide the rise in the count by the gain per burst, $Y_\text{c}-1$. A rise of 1000 above 0.1 mm needs about six lost drops of 6.5 mm. With several parent sizes, add up the gain at each size. When drops break by hitting each other, two parents go and the gain is $Y_\text{c}-2$. Single bursts differ, so expect rough agreement.
3. **Is their material still there in smaller pieces?** Six lost drops of 6.5 mm are 0.86 g of water. Look for it between the cutoff and the parent size, and allow for the width of your size classes. An unchanged total is not enough, because drops that merged also keep it. If much of the water is not there, do not decide yet. It may have settled out or stuck to the walls, or it may be in pieces below the cutoff.

<a id="theory-5.5.3-p18"></a>
Three yeses point to breakup. An equal loss and gain of material could imitate it, so compare the sizes with the pieces of single bursts. The table compares the air with how it was before the change, and it includes cases in which the count does not rise.

| Cause | Largest particles | Material seen | Count seen |
| --- | --- | --- | --- |
| Breakup, little material below the cutoff | fewer | same, or a little less | up |
| Breakup, much material below the cutoff | fewer | much less | up, level or down |
| New particles from [vapor](nucleation-survival.md), a spray or a surface, or small ones that grow past the cutoff | not fewer | up, but little if they are small | up |
| Coagulation | fewer near the old size if they merge with each other, with larger ones in their place | about the same | down |
| Large drops settle while a spray adds small ones | fewer | much less | up |

<a id="theory-5.5.3-p25"></a>
Breakup with much material below the cutoff can show the same signs as settling with a spray. To tell them apart, measure the fines or what settled, and compare the sizes of the small drops with the pieces of single bursts.

<a id="theory-5.5.3-p21"></a>
Four other cases can still mislead, and each has a check.

- Fresh parents replace the ones that burst, so the large drops hold level. Stop the supply, or compare the number supplied with the number left.
- A clump that sheds only fine grains keeps its size. Measure its mass.
- Parents too large for the counter are never seen to vanish. Measure them with another instrument.
- Vapor can carry water from large drops to small ones, which then grow past the cutoff. Watch whether the large drops shrink slowly or vanish at full size.

<a id="theory-5.5.3-p15"></a>
Apply the same test to dust, but not the numbers above. Surface tension holds a drop together, while contact forces hold a clump of grains. A fast stream of air can tear apart a clump as it lifts from a powder [[5]](#fuks "Fuks (1958 translation) · §58, pp. 413–414 · At high air speeds whole aggregates are pulled out of a powder and broken up at once. No rate or fragment sizes are given."), which raises the count after the material has entered the air. Its rate and fragments need their own measurements. Even for water, the rates here belong to distilled drops of 5.5 mm and wider.

> A burst removes one parent and adds all of its pieces. The material does not change. The count above a cutoff rises by the number of pieces wider than that cutoff, minus one if the parent was counted too. A 6.5 mm drop leaves 160 droplets wider than 0.1 mm, and more that nobody counted. So give every count with its cutoff. If pieces keep breaking until most are below the cutoff, the seen count falls although nothing is lost. When the counter can see the parents, blame breakup for a rising count only if parents are lost, after allowing for any supply, and their material turns up in smaller pieces.

<a id="theory-5.5.3-p19"></a>
Breakup sends material to smaller sizes. Coagulation and growth send it to larger ones at the same time. How do we keep account of all of them on one size axis? Return to the [general dynamic equation in §I.5.3](general-dynamic-equation.md#theory-5.3.2) to place these gains and losses alongside growth and collisions. A fragment that leaves one size bin can still be in the air. What takes it out of the air when it [passes over grass](../clouds/dry-deposition.md#theory-6.5)?

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="komabayasi"></a>
[1] Makoto Komabayasi, Takehiko Gonda and Kenji Isono (1964). *Life time of water drops before breaking and size distribution of fragment droplets*. Journal of the Meteorological Society of Japan 42(5), 330–340. [DOI 10.2151/jmsj1923.42.5_330](https://doi.org/10.2151/jmsj1923.42.5_330). Pp. 331–338, Tables 1–2 and Figs. 5 and 7. Return to [the experiment](#theory-5.5.1-p1), [half-lives and counts](#theory-5.5.1-p2), [age of a drop](#theory-5.5.1-p8), [results below 5.5 mm](#theory-5.5.2-p5), [finer counts](#theory-5.5.2-p6) or [the smallest droplets](#theory-5.5.3-p2).

<a id="gabriel"></a>
[2] Pierre Gabriel and Francesco Salvarani (2016). *Exponential relaxation to self-similarity for the superquadratic fragmentation equation*. [arXiv 1309.2480v3](https://arxiv.org/abs/1309.2480v3). Eqs. 2, 3, 5 and 7, pp. 1–3. Return to [the balance](#theory-5.5.1-p4) or [random cuts](#theory-5.5.2-p13).

<a id="emersic"></a>
[3] Christopher Emersic and Paul J. Connolly (2011). *The breakup of levitating water drops observed with a high speed camera*. Atmospheric Chemistry and Physics 11, 10205–10218. [DOI 10.5194/acp-11-10205-2011](https://doi.org/10.5194/acp-11-10205-2011). §1, p. 10206. Return to [collisions](#theory-5.5.1-p9).

<a id="kaur"></a>
[4] Gurmeet Kaur, Randhir Singh, Mehakpreet Singh, Jitendra Kumar and Themis Matsoukas (2017). *Analytical approach for solving population balances: a homotopy perturbation method*. [arXiv 1712.09013](https://arxiv.org/abs/1712.09013). Eq. 4.7, p. 12. Return to [the exact solution](#theory-5.5.3-p8).

<a id="fuks"></a>
[5] N. A. Fuks (1958), also spelled Fuchs. *The Mechanics of Aerosols*. Translated by E. Lachowicz from the 1955 original, CWL Special Publication 4-U. [DTIC AD0227876](https://archive.org/download/DTIC_AD0227876/DTIC_AD0227876.pdf). §58, pp. 413–414. Return to [clumps of dust](#theory-5.5.3-p15).

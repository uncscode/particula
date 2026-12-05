"""Plot the paired cloud snapshot with independently scaled, zero-based rows."""
from pathlib import Path
import argparse
import csv
import io
import zipfile
import matplotlib.pyplot as plt
from matplotlib.path import Path as VectorPath
from matplotlib.patches import PathPatch, Rectangle, RegularPolygon
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parent
TITLE = "In simulated cirrus, the cloud with less ice can still block more light"
ALT = ("Fifteen minutes into the same dry-air pulse, the cloud formed on freeze-dried "
       "cores held 0.025 mg of ice per cubic metre and removed 0.169% of the direct "
       "804 nm beam. The cloud formed on re-compacted cores held 0.045 mg per cubic "
       "metre and removed 0.060%. Crystal drawings illustrate relative size and number.")
INK, TEAL, RUST = "#243E43", "#135963", "#A44D21"
PAPER, WATER = "#FBF2E3", "#CAD9D2"


def cloud(ax, x, color, small):
    outline = [(0, 37), (-8, 34), (-6, 22), (4, 21),
               (4, 10), (16, 8), (23, 12), (32, -3), (48, 2), (54, 11),
               (67, 4), (77, 10), (79, 18), (96, 15), (107, 33), (91, 38),
               (68, 43), (22, 44), (0, 37)]
    path = VectorPath([(x+a,37+b) for a,b in outline],
                      [VectorPath.MOVETO]+[VectorPath.CURVE4]*(len(outline)-1))
    ax.add_patch(PathPatch(path,facecolor=WATER,edgecolor=INK,lw=1.15))
    particles = ([(9,28),(20,21),(29,31),(37,15),(43,25),(54,33),(61,20),
                  (71,29),(84,25)] if small else [(23,25),(64,25)])
    for dx,dy in particles:
        ax.add_patch(RegularPolygon((x+dx,37+dy),6,radius=2.5 if small else 7.1,
                                    facecolor=PAPER,edgecolor=color,lw=1.05))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parents[1] / "website/public/study-data/wagner-cirrus/figure-data.zip")
    parser.add_argument("--output", type=Path, default=ROOT.parents[1] / "docs/images/wagner-cirrus/toc.svg")
    args = parser.parse_args()
    with zipfile.ZipFile(args.data) as archive, archive.open("toc.csv") as stream:
        data = {row["coating"]: row for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8"))}
    rows = [data["dried"], data["compact"]]
    mass = [float(r["IWC_mg_m3"]) for r in rows]
    extinction = [100*(1-float(r["direct_fraction"])) for r in rows]
    assert mass[0] < mass[1] and extinction[0] > extinction[1]
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        ax = fig.add_axes([0,0,1,1])
        ax.set(xlim=(0,300),ylim=(300,0),aspect="equal")
        ax.axis("off")

        def label(x,y,s,size,bold=False,color=INK):
            ax.text(x,y,s,fontsize=size,fontweight="bold" if bold else "normal",
                    ha="left",va="center",color=color)

        label(16,20,"15 min into dry mixing",12,True)
        cloud(ax,24,TEAL,True)
        cloud(ax,174,RUST,False)
        label(16,96,"Freeze-dried cores",8.1,True,TEAL)
        label(161,96,"Re-compacted cores",8.1,True,RUST)
        for y, heading, values, scale, suffix in [
            (135,"Suspended ice (mg/m³)",mass,.05,""),
            (224,"Direct 804 nm light removed",extinction,.2,"%"),
        ]:
            label(16,y,heading,10.7,True)
            for x, value, color in zip([17,162],values,[TEAL,RUST]):
                length=116
                ax.plot([x,x+length],[y+20,y+20],color=WATER,lw=7,solid_capstyle="butt")
                ax.add_patch(Rectangle((x,y+16),length*value/scale,8,facecolor=color,zorder=3))
                label(x,y+43,f"{value:.3f}{suffix}",13,True,color)
        add_toc_logo(fig,corner="top right")
        save_toc_svg(fig,args.output,title=TITLE,description=ALT)
        plt.close(fig)


if __name__=="__main__":
    main()

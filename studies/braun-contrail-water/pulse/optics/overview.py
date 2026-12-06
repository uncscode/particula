"""Render an original schematic of the FT5 flight and generic CAS readout."""
from pathlib import Path
from xml.etree import ElementTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path
from matplotlib.path import Path as PlotPath
from matplotlib.patches import Ellipse, FancyArrowPatch, PathPatch, Rectangle
from matplotlib.transforms import Affine2D
import numpy as np

ROOT = Path(__file__).resolve().parent
INK = "#193746"
SUB = "#42616c"
BLUE = "#246b91"
TEAL = "#157d77"
ORANGE = "#b86129"
RULE = "#a4b8bf"

fig, ax = plt.subplots(figsize=(14.7, 8.25))
fig.subplots_adjust(left=0.02, bottom=0.022, right=0.984, top=0.988)
ax.set(xlim=(0, 16.2), ylim=(0, 9), aspect="equal")
ax.axis("off")


def label(x, y, text, size=13, color=INK, **kwargs):
    return ax.text(x, y, text, fontsize=size, color=color, fontfamily="DejaVu Sans",
                   ha=kwargs.pop("ha", "left"), va="top", linespacing=1.24, **kwargs)


def arrow(start, end, color, width=1.7, head=11, **kwargs):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=head,
                                 linewidth=width, color=color, shrinkA=0, shrinkB=0,
                                 **kwargs))


def aircraft(x, y, scale, color):
    """Draw the TOC silhouette with its nose pointing into the flight direction."""
    template = ROOT.parents[1] / "figures" / "toc.svg.in"
    plane = ElementTree.parse(template).find(".//*[@id='plane']")
    transform = Affine2D().scale(-scale, -scale).translate(x, y) + ax.transData
    codes = {"moveTo": PlotPath.MOVETO, "lineTo": PlotPath.LINETO,
             "qCurveTo": PlotPath.CURVE3, "curveTo": PlotPath.CURVE4}
    for shape in plane:
        pen = RecordingPen()
        parse_path(shape.attrib["d"], pen)
        vertices, commands = [], []
        for operation, points in pen.value:
            if operation == "closePath":
                vertices.append((0, 0))
                commands.append(PlotPath.CLOSEPOLY)
            else:
                vertices.extend(points)
                commands.extend([codes[operation]] * len(points))
        ax.add_patch(PathPatch(PlotPath(vertices, commands), transform=transform,
                               facecolor=shape.get("fill", color), edgecolor="none", zorder=4))


label(.18,8.93,"Following water from the emulator to the chase-aircraft detector",
      size=23.5, weight="bold")
label(.20,8.40,"Nephele flight FT5   ·   12 December 2023",size=13.2,color=SUB)
ax.add_patch(Rectangle((.05, 4.42),16.02,3.48,facecolor="#f2f7f8",edgecolor="none"))
label(.27,7.75,"Convair C131  /  lead aircraft",size=15,weight="bold")
label(.27,7.35,"Measured at source",size=12.4,color=BLUE,weight="bold")
label(.27,7.08,"Outlet temperature, humidity, dry airflow\nand metered N₂O tracer release.",size=12.1)
label(.27,6.46,"Assumed in the parcels",size=12.4,color=ORANGE,weight="bold")
label(.27,6.18,"Dry seed sizes, number and composition.",size=12.1)
label(6.22,7.75,"Mixing wake",size=15,weight="bold")
label(6.22,7.35,"Modeled physical history",size=12.4,color=ORANGE,weight="bold")
label(6.22,7.08,"Cold air mixes in. Droplets form,\nfreeze, grow or sublimate.",size=12.1)
label(6.22,6.46,"Middle passage",size=12.4,color=BLUE,weight="bold")
label(6.22,6.18,"Mean aircraft separation ≈1.46 km.\nReference travel time ≈15 s.",size=12.1)
label(11.46,7.75,"Piper Cheyenne  /  chase aircraft",size=15,weight="bold")
label(11.46,7.35,"Measured downstream",size=12.4,color=BLUE,weight="bold")
label(11.46,7.08,"CAPS counted and optically sized ice.\nNearby gas inlets sampled N₂O, CO₂\nand water vapor.",size=12.1)
aircraft(2.05, 5.22, .020, "#243E43")
aircraft(13.40, 5.20, .013, "#135963")
arrow((3.45,4.68),(2.67,4.68),INK,width=1.25,head=9)
label(3.55,4.78,"Flight direction",size=10.4,color=SUB)
# Released plumes and the chase sampling location are deliberately schematic.
xx=np.linspace(2.86,12.85,130)
spread=np.linspace(.035,.39,len(xx))
zz=5.15+.025*np.sin((xx-2.8)*1.4)
ax.fill_between(xx,zz-spread,zz+spread,color="#bce4e0",alpha=.83)
ax.plot(xx,zz,c=TEAL,lw=1.45,zorder=2)
for sign in [-1,1]:
    curve=5.15+sign*(.34*np.exp(-.23*(xx-2.86))+.045)
    ax.plot(xx,curve,c=ORANGE,lw=1.15,ls=(0,(3,2)))
label(4.0,5.65,"Engine exhaust · CO₂",size=10.1,color=ORANGE)
label(6.22,4.85,"Emulator vapor · N₂O tracer",size=10.6,color=TEAL,weight="bold")
ax.scatter([12.85],[5.15],s=28,color=TEAL,zorder=5,edgecolors="white",lw=.6)
label(11.55,4.67,"Cloud probe and gas inlets",size=10.5,color=SUB)

label(.2,4.15,"How one crystal becomes a count in an optical size channel",
      size=18,weight="bold")
label(.22,3.74,"Cloud and Aerosol Spectrometer (CAS), the small-particle sensor on CAPS",
      size=11.7,color=SUB)
x0=[.25,4.18,8.22,12.28]
for x in [4.00,8.04,12.10]:
    ax.plot([x,x],[.81,3.38],c=RULE,lw=.65)
for x,title in zip(x0,["Light scatters","Optics collect light","Electronics record a peak","Calibration assigns a bin"]):
    label(x,3.28,title,size=13.3,weight="bold")

# Detector principle, no assumed FT5-specific electronics scale.
y=2.49
arrow((.48,y),(1.68,y),BLUE,2.3,10)
ax.scatter([1.85],[y],s=85,c="#c6e4ed",ec=BLUE,zorder=5)
for slope in [-.43,-.20,.20,.43]:
    arrow((1.94,y),(2.90,y+slope),TEAL,1.20,8)
for sy in [-.26,.26]:
    ax.plot([4.50,5.68],[y,y+sy],c=TEAL,lw=1.5)
    ax.plot([5.69,6.62],[y+sy,y+sy*.23],c=TEAL,lw=1.3)
ax.add_patch(Ellipse((5.68,y),.16,.83,facecolor="#dcecf3",edgecolor=BLUE,lw=1.1))
ax.add_patch(Rectangle((6.64,y-.20),.18,.40,facecolor=BLUE))
ax.plot([8.48,11.0],[2.22,2.22],c=RULE,lw=1)
t=np.linspace(8.54,10.95,150)
pulse=.7*np.exp(-((t-9.75)/.33)**2)
ax.plot(t,2.22+pulse,c=BLUE,lw=2)
ax.scatter([9.75],[2.92],s=17,c=BLUE)
ax.plot([9.79,10.70],[2.92,2.92],c=BLUE,lw=.8,ls=":")
barx=np.array([12.6,13.10,13.85,14.56,15.15])
for j in range(len(barx)-1):
    ax.add_patch(Rectangle((barx[j],2.23),barx[j+1]-barx[j],.47,ec=INK,
                           fc=("#bce4e0" if j==2 else "#e7eff0"),lw=1))
arrow((14.17,3.00),(14.17,2.75),TEAL,1.35,9)
label(x0[0],1.86,"A crystal crosses the laser.\nSize, shape and refractive\nindex affect its signal.",size=12.1)
label(x0[1],1.86,"Collection optics direct a\nportion of the forward-scattered\nlight to a photodetector.",size=12.1)
label(x0[2],1.86,"An accepted particle produces\na pulse. Its peak amplitude\nsupplies the sizing signal.",size=12.1)
label(x0[3],1.86,"Thresholds map pulse height\nto an optical size channel.\nThe flight published bin totals.",size=12.1)
ax.plot([.21,15.94],[.68,.68],color=RULE,lw=.7)
label(.22,.53,"A new threshold inside the 1.10–2.83 µm channel needs pulse heights and a calibrated optical response.",
      size=12.7,weight="bold",color=TEAL)
fig.savefig(ROOT/"overview.png", dpi=210, facecolor="white",metadata={"Software":"Matplotlib"})
plt.close(fig)

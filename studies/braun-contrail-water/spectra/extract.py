# %% Braun et al., Figure S1. Upper-left origin in the page-2 native image.
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
EDGES = [64, 74.5, 82.5, 89.5, 96.5, 102, 107, 157.5, 188.5, 207, 217.5,
         225.5, 232.5, 251.5, 261.5, 278.5, 285.5, 292.5, 299.5, 305, 312]
# Center of the horizontal stroke, excluding round markers. NaN marks a trace
# falling below the plot or lacking a visible plateau. The cyan overlap at
# x=189–207, 207–217 and 233–251 allows both blue and green reads.
YS = {
    'blue': [119,149.5,121.5,105.5,101.5,87.5,33.5,43,70,102.5,126,141,
             172,226.5,230.5,None,None,None,None,None],
    'orange':[67.5,75.5,53.5,48,37,34,15,33.5,93.5,172.5,None,None,
              None,None,None,None,156.5,None,None,None],
    'green':[132,149.5,135,131.5,123,114,66.5,61,70,101,121.5,132,
             172,217,None,212.5,210,227,None,230],
}
AEI = dict(blue=4.6e14, orange=2.5e15, green=1.8e14)
ED = dict(blue=4.2, orange=2.8, green=5.1)
UTC = dict(blue="20:28:59", orange="20:34:53", green="20:38:14")
# 1 and 10 um at x=102,225. Least-squares calibration of y for ticks
# with log10 density = 2,3,4,5,6,7 at y=237,196,155,113,72,31.
def diameter(x):
    return 10 ** ((np.asarray(x) - 102) / 123)

def density(y):
    m, b = np.polyfit([237,196,155,113,72,31], np.arange(2,8), 1)
    return 10 ** (m*np.asarray(y) + b)

def main():
    edges = diameter(EDGES)
    # First and last strokes are constrained by ends of visible ink and the
    # 0.5–50 um instrument window. Clip endpoints to the nominal window.
    edges = np.clip(edges, 0.5, 50)
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-f","2","-l","2","-j",str(ROOT/"supplement.pdf"),
                        str(Path(tmp)/"figure")],check=True)
        im = Image.open(Path(tmp)/"figure-000.jpg").convert("RGB")
        fig, ax = plt.subplots(figsize=(12,5.7))
        ax.imshow(im); ax.set(xlim=(50,326),ylim=(243,3),xlabel="embedded image x (px)",ylabel="y (px)")
        for name, raw_y in YS.items():
            y = np.array(raw_y, dtype=float)
            counts = np.nan_to_num(density(y)) * np.diff(np.log10(edges))
            df = pd.DataFrame(dict(color=name,utc=UTC[name],aei_per_kg=AEI[name],
                    effective_diameter_um=ED[name],x_left=EDGES[:-1],x_right=EDGES[1:],
                    y_plateau=y,lower_um=edges[:-1],upper_um=edges[1:],
                    density_per_log10_cm3=density(y),number_fraction=counts/counts.sum()))
            frames.append(df)
            ax.scatter((np.asarray(EDGES[:-1])+EDGES[1:])/2, y, s=39,
                       facecolors="none",edgecolors=dict(blue="#022478",orange="#c34700",green="#083e16")[name])
        ax.grid(False)
        fig.tight_layout(); fig.savefig(ROOT/"overlay.png",dpi=145); plt.close(fig)
    pd.concat(frames).to_csv(ROOT/"bins.csv",index=False,float_format="%.12g")
    summary=[]
    for frame in frames:
        lo=frame.lower_um; hi=frame.upper_um; p=frame.number_fraction
        for label,d in [('geometric',np.sqrt(lo*hi)),('arithmetic',(lo+hi)/2)]:
            m2=p@d**2; m3=p@d**3
            summary.append(dict(color=frame.color.iloc[0],center=label,D30_um=m3**(1/3),
                         D32_um=m3/m2,mass_kg_kg=frame.aei_per_kg.iloc[0]*917*np.pi/6*1e-18*m3))
    pd.DataFrame(summary).to_csv(ROOT/"midpoints.csv",index=False,float_format="%.12g")

if __name__ == "__main__":
    main()

"""Independent source-inventory, nonvolatile aerosol and RH checks for Braun FT5.

Figures 7 and 9 from Braun et al. (2026), DOI 10.5194/amt-19-7951-2026,
CC BY 4.0. The Figure 9 humidity curves are computed benchmarks. The Figure 7
traces and S1 emission indices are observations.
"""
# %%
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
TRACER = HERE.parent / "tracer"
PRESSURE = 40000.0
R = 8.314462618
WATER_M = 0.01801528
SUPPLY = 8.938

def saturation_water(t):
    """Murphy and Koop (2005), Eq. 10, Pa with T in K."""
    return np.exp(54.842763 - 6763.22/t - 4.210*np.log(t) + 0.000367*t
                  + np.tanh(0.0415*(t-218.8))*(53.878-1331.22/t
                        - 9.44523*np.log(t)+0.014025*t))

def centerline(x):
    return 109752 * (x + 0.20) ** -1.23

# Chaser nonvolatile particle counter trace on its own RIGHT ordinate.
rgb = np.asarray(Image.open(TRACER / "figure7.png").convert("RGB"), dtype=float)
pixels = np.arange(180, 1652)
clock = (pixels-372.5) * 300/343 + 300
dist = np.linalg.norm(rgb[38:245, pixels] - [108,0,79], axis=2)
y = np.array([np.median(loc)+38 if len(loc:=np.flatnonzero(c<55)) else np.nan
              for c in dist.T])
# The 200,000 cm^-3 tick is on the right y-axis at y=120.5.
concentration = (237-y)*200000/(237-120.5)
# Same off-trail baselines used by tracer/extract.py. Clipping is not used.
brackets = dict(blue=((522,535),(591,609)),orange=((839,847),(922,942)),
                green=((1061,1084),(1204,1219)))
indices = dict(blue=4.6e14, orange=2.5e15, green=1.8e14)
ambient = pd.read_csv(TRACER / "matched-windows.csv")
rows = []
for s,index in indices.items():
    obs = ambient[(ambient.spectrum == s) & (ambient.window == "passage")].iloc[0]
    inside = (clock>=obs.start) & (clock<=obs.end)
    outside = np.logical_or.reduce([(clock>=a)&(clock<=b) for a,b in brackets[s]])
    for t, rh in [(320.,.34),(321.,.365),(322.,.39)]:
        water_pressure=rh*saturation_water(t)
        source_volume=SUPPLY*R*t/(WATER_M*water_pressure)
        # At 12 m the water-supersaturated region has ended in the authors'
        # representative model. Assume every seed entrained by then forms one
        # surviving, detectable ice crystal, with no losses or breakup.
        source_moles=PRESSURE*source_volume/(R*t)
        for source_ppm in [815.,845.]:
            fraction = centerline(12)/(source_ppm*1.e3)
            ambient_volume=(1/fraction-1)*source_moles*R*obs.temp_K/PRESSURE
            rows.append(dict(passage=s,source_K=t,source_RHw=rh,
                tracer_source_ppm=source_ppm,source_volume_m3_per_equivkg=source_volume,
                duct_seeds_min_per_cm3=index/source_volume/1e6,
                ambient_seeds_min_per_cm3=index/ambient_volume/1e6,
                chaser_nvPM_in_passage_mean_cm3=np.nanmean(concentration[inside]),
                chaser_nvPM_off_passage_median_cm3=np.nanmedian(concentration[outside]),
                nvPM_visible_coverage=np.isfinite(concentration[inside]).mean(),
                passage_tracer_vs_centerline=obs.n2o_ppb/centerline(obs.separation_m),
                centerline_ppb_at_mean_distance=centerline(obs.separation_m)))
pd.DataFrame(rows).to_csv(HERE/"source-checks.csv",index=False,float_format="%.8g")

# %%
# Digitize model RH curves using the exact Figure 9c pixel axes. Exclude the
# colored legend, which lies above the curves at x>10 m. Section 4.2 reports
# RHw falls below 100% within 12 m in the condensing case.
fig = np.asarray(Image.open(HERE.parent/"plume"/"figure9-source.png").convert("RGB"),dtype=float)
cols=np.arange(1319,1851)
points=[]
for case,color in [('droplet formation',[255,125,208]),('no droplet formation',[1,135,0])]:
    d=np.linalg.norm(fig[184:1000,cols]-color,axis=2)
    for j,col in enumerate(cols):
        yy=np.flatnonzero(d[:,j]<55)+184
        if col>1435:
            yy=yy[yy>340]
        if yy.size:
            ordinate=np.median(yy)
            points.append(dict(case=case,x_m=(col-1318.5)*40/(1763.5-1318.5),
                RHw_pct=(999-ordinate)*1200/(999-267.5),
                RHw_upper_stroke_pct=(999-np.min(yy))*1200/(999-267.5)))
reference=pd.DataFrame(points)
reference.to_csv(HERE/"figure9c-reference.csv",index=False,float_format="%.4f")
for case,curve in reference.groupby("case"):
    peak=curve.loc[curve.RHw_upper_stroke_pct.idxmax()]
    below=curve[(curve.x_m>peak.x_m)&(curve.RHw_pct<100)]
    print(case,"peak (x, RHw)",peak.x_m,peak.RHw_upper_stroke_pct,
          "first <100% after peak",below.x_m.min())
result=pd.DataFrame(rows)
print(result.groupby("passage")[["duct_seeds_min_per_cm3","ambient_seeds_min_per_cm3",
        "chaser_nvPM_in_passage_mean_cm3","chaser_nvPM_off_passage_median_cm3",
        "passage_tracer_vs_centerline"]].agg(["min","max"]).to_string())

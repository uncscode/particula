"""Extract plotted FT5 channels and compare independently specified windows.

Use the original Figure 7 web PNG from Braun et al. (2026), CC BY 4.0.
Coordinates are zero-based original pixels, sorted from top left.
"""
# %%
from pathlib import Path
import argparse
import itertools
import numpy as np
import pandas as pd
from PIL import Image
from scipy.integrate import trapezoid

HERE = Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--pdf-image', action='store_true', help='Use the registered native journal PDF image.')
parser.add_argument('--output', type=Path, default=HERE)
parser.add_argument('--from-digits', action='store_true', help='Use already digitized graphical data.')
args=parser.parse_args()
ROOT=args.output
ROOT.mkdir(exist_ok=True, parents=True)
if args.from_digits:
    raw=pd.read_csv(HERE/('figure7-native-digitized.csv' if args.pdf_image else 'figure7-digitized.csv'))
    clock=raw.iloc[:,0].to_numpy()
    SPECS=[name for name in raw.columns[1:] if not name.endswith(('_lo','_hi'))]
else:
    im=Image.open(HERE/('figure7-native.png' if args.pdf_image else 'figure7.png'))
    if args.pdf_image:
        # Register original TIFF-derived PDF pixels to the web frame using clock
        # ticks 20:25 and 20:40 and the top and bottom axes. Affine resampling
        # makes colors and overdraw a distinct extraction control, not new data.
        sx=(1541.-394.)/(1401.5-372.5)
        sy=(1189.5-19.5)/(1085.5-36.5)
        im=im.transform((1892,1203),Image.Transform.AFFINE,
            (sx,0,394.-372.5*sx,0,sy,19.5-36.5*sy),Image.Resampling.BILINEAR)
    image=np.asarray(im).astype(float)
    # name, color, inner frame, two labeled pixel-y/value pairs
    SPECS = {
        'ice_cm3': ((215, 0, 0), (38, 245), (237, 0), (48.5, 200)),
        'n2o_ppb': ((140, 60, 255), (248, 455), (405, 400), (269, 600)),
        'co2_ppm': ((255, 165, 48), (248, 455), (379.5, 450), (272.5, 500)),
        'water_ppm': ((2, 136, 0), (458, 665), (596, 200), (520.5, 250)),
        'rhi_pct': ((0, 172, 199), (668, 874), (823.5, 75), (736.5, 100)),
        'ambient_rhi_pct': ((0, 65, 57), (668, 874), (823.5, 75), (736.5, 100)),
        'temperature_K': ((255, 127, 209), (878, 1084), (1005.5, 231.15), (935.5, 232.15)),
        'distance_m': ((75, 36, 0), (878, 1084), (1025, 500), (954.5, 1000)),
    }
    pixels = np.arange(180, 1652)
    # Axis labels at 20:25, 20:30, 20:35, 20:40.
    slope, offset = np.polyfit([372.5, 715.5, 1058.5, 1401.5], [300,600,900,1200], 1)
    clock = pixels*slope + offset

    def extract_trace(name, spec):
        color, (top,bottom), (y0,v0), (y1,v1) = spec
        delta = np.linalg.norm(image[top:bottom+1, pixels]-color,axis=2)
        colors = image[top:bottom+1, pixels]
        mask = delta < 55
        if name == 'n2o_ppb':
            # On the shared flat ledge, purple is partly hidden by orange.
            # The violet excess survives even where its opaque core disappears.
            red,green,blue = np.moveaxis(colors,-1,0)
            mask = (blue-green>50) & (blue-red>8) & (red-green>12)
        rows = []
        for i in range(len(pixels)):
            yy = np.flatnonzero(mask[:,i]) + top
            # Red is overplotted at zero by the dark-purple nonvolatile number trace.
            # Assign zero only if the purple stroke occupies the zero ordinate.
            if not len(yy) and name == 'ice_cm3' and np.min(
                    np.linalg.norm(image[235:239, pixels[i]]-[108,0,79],axis=1)) < 60:
                yy = np.array([237])
            rows.append(np.quantile(yy,[.05,.5,.95]) if len(yy) else [np.nan]*3)
        arr = (np.array(rows)-y0)*(v1-v0)/(y1-y0)+v0
        return arr

    series = {k:extract_trace(k,v) for k,v in SPECS.items()}
    raw = pd.DataFrame({'seconds_after_2020_utc':clock})
    for name, vals in series.items():
        raw[name] = vals[:,1]
        raw[name+'_lo'] = vals[:,2]
        raw[name+'_hi'] = vals[:,0]
    raw.to_csv(ROOT/'figure7-digitized.csv',index=False,float_format='%.4f')
interpolated = raw.interpolate(limit_area='inside')

# %%
# Fixed control/background windows selected from the plotted off-passage ledges.
# Blue and green include isolated signals. Orange spans both bursts next to the
# printed time. Keep 3 s or more clear of near-vertical trace boundaries.
# All times are seconds since 20:20 UTC.
events = {
    'blue': (539,(537,586),(522,535),(591,609)),
    'orange': (893,(861,917),(839,847),(922,942)),
    'green': (1094,(1092,1198),(1061,1084),(1204,1219)),
    'off-plume control': (706,(695,717),(665,685),(723,737))
}

def interp(values, times):
    return np.interp(times,clock,values)

def integral(name, interval, left, right, lag=0, bound='', bg_mode='linear'):
    t = np.linspace(*interval, 1+int((interval[1]-interval[0])*4))
    v = interp(interpolated[name+bound],t+lag)
    lv, rv = [np.nanmedian(raw[name][(clock>=a)&(clock<=b)]) for a,b in (left,right)]
    if bg_mode=='linear':
        bg = np.interp(t+lag,[np.mean(left),np.mean(right)], [lv,rv])
    else:
        bg = lv if bg_mode=='left' else rv
    return trapezoid(v-bg,t)/(t[-1]-t[0])

def stats():
    measurements, sensitivity, at_time=[],[],[]
    for label,(center,win,left,right) in events.items():
        for interval_name, interval in [('center ±2 s',(center-2,center+2)),
                                         ('center ±5 s',(center-5,center+5)),
                                         ('center ±10 s',(center-10,center+10)),
                                         ('passage',win)]:
            def get(name, lag=0, bound='', bg_mode='linear'):
                return integral(name,interval,left,right,lag,bound,bg_mode)
            means = {n:get(n) for n in ['ice_cm3','n2o_ppb','co2_ppm','water_ppm']}
            limited = np.abs(means['n2o_ppb']) < 8
            ratio = means['ice_cm3']/means['n2o_ppb'] if means['n2o_ppb']>0 else np.nan
            row = dict(spectrum=label,window=interval_name,start=interval[0],end=interval[1],
                       **means,ice_per_tracer=ratio,below_design_limit=limited)
            inside=(clock>=interval[0]) & (clock<=interval[1])
            for name in SPECS:
                row['visible_'+name]=raw[name][inside].notna().mean()
            row['temp_K']=np.mean(interpolated.temperature_K[inside])
            row['separation_m']=np.mean(interpolated.distance_m[inside])
            row['ambient_rhi_pct']=np.mean(interpolated.ambient_rhi_pct[inside])
            measurements.append(row)
            # Clock-read shift shared between probes; additional sampling delay
            # applied to the gas. The 5th/95th pixel ranks are deterministic
            # alternatives within the overdrawn trace, not confidence limits.
            for shift,gaslag,edge,bg in itertools.product([-2,0,2],[-2,-.5,0,.5,2],
                         ['center','low','high'],['left','linear','right']):
                eb={'center':('',''),'low':('_lo','_hi'),'high':('_hi','_lo')}[edge]
                ice=get('ice_cm3',shift,eb[0],bg)
                den=get('n2o_ppb',shift+gaslag,eb[1],bg)
                sensitivity.append(dict(spectrum=label,window=interval_name,
                       shift=shift,gaslag=gaslag,edge=edge,background=bg,ice_cm3=ice,
                       n2o_ppb=den,ice_per_tracer=ice/den if den>0 else np.nan))
        for lag in [-3,-2,-1,0,1,2,3]:
            at_time.append(dict(spectrum=label,offset=lag,**{n:interp(interpolated[n],center+lag) for n in SPECS}))
    return [pd.DataFrame(z) for z in (measurements,sensitivity,at_time)]

summary,sensitivity,at_time=stats()
summary.to_csv(ROOT/'matched-windows.csv',index=False,float_format='%.5f')
sensitivity.to_csv(ROOT/'timing-sensitivity.csv',index=False,float_format='%.5f')
at_time.to_csv(ROOT/'at-label.csv',index=False,float_format='%.5f')
print(summary[['spectrum','window','ice_cm3','n2o_ppb','co2_ppm','water_ppm','ice_per_tracer','visible_n2o_ppb','visible_ice_cm3','temp_K','separation_m']].round(2).to_string(index=False))
# %%
# Conditional passage mass balance. Same gas and ice windows as above. N2O molar
# fraction at the outlet (campaign means quoted in sections 2 and 4), together
# with conditional water partial pressure, defines emitted H2O per tagged molecule.
# Use e_ex = e_amb + G*(T_ex - T_amb); do not pair Fig 11 with one timed spectrum.
# G brackets published Fig 12 sequence; T_ex bounded by Fig 11 exhaust envelope.
# These combinations are source scenarios rather than the exact observed flows.
import math
from scipy.constants import R
from itertools import product
M_WATER=0.01801528
DENSITY_ICE=917.
PRESSURE=40000.
source_rows=[]
for row in summary[summary.window.eq('passage') & ~summary.spectrum.eq('off-plume control')].itertuples():
    # Whole-passage cases. Two volume conventions represent two interpretations
    # of the plotted ice density. The authors' Eq. 3 explicitly requires STP
    # for an input count concentration expressed per standard cubic meter.
    for g,tex,tracer_ppm,ref in product((44,50.5,57),(320.,321.,322.),(815.,845.),('STP','ambient')):
        v_m = R*273.15/101325. if ref=='STP' else R*row.temp_K/PRESSURE
        # Murphy and Koop ice saturation, Eq. 7, Pa; ambient at CR2 RHi.
        T=row.temp_K
        e_ice=np.exp(9.550426-5723.265/T+3.53068*np.log(T)-0.00728332*T)
        e_air = row.ambient_rhi_pct/100*e_ice
        e_ex = e_air + g*(tex-T)
        h2o_per_tracer=(e_ex/PRESSURE)/(tracer_ppm*1.e-6)
        water_kg_m3=row.n2o_ppb*1e-9*h2o_per_tracer*M_WATER/v_m
        n=row.ice_cm3*1e6
        d_closure=(water_kg_m3/(n*DENSITY_ICE*np.pi/6.))**(1/3)*1e6
        index=8.938*n/water_kg_m3
        source_rows.append(dict(spectrum=row.spectrum,reference_volume=ref,
                         mixing_slope_pa_per_K=g,exhaust_K=tex,source_n2o_ppm=tracer_ppm,
                         h2o_mol_per_tracer_mol=h2o_per_tracer,
                         water_vapor_available_ppm=row.n2o_ppb*h2o_per_tracer*.001,
                         index_per_kg=index,closure_diameter_um=d_closure))
source=pd.DataFrame(source_rows)
source.to_csv(ROOT/'source-scenarios.csv',index=False,float_format='%.10g')
print(source.groupby(['spectrum','reference_volume'])[['water_vapor_available_ppm','index_per_kg','closure_diameter_um']].agg(['min','max']).to_string())
# %%
# Classify plot samples by tracer strength and integrate only the selected
# times. These are approximate subintervals of a raster, not independent data.
gate_rows=[]
for label,(center,win,left,right) in events.items():
    if label=='off-plume control':
        continue
    t=np.arange(win[0]+.125,win[1],.25)
    def difference_at(name, times, bound=''):
        l,r=[np.nanmedian(raw[name][(clock>=a)&(clock<=b)]) for a,b in (left,right)]
        background=np.interp(times,[np.mean(left),np.mean(right)],[l,r])
        return interp(interpolated[name+bound],times)-background
    for gate, lag, offset_ppb, edge in product((8,10,12),(0,-2,2),(-1.5,0.,1.5),('low','center','high')):
        ib,gb={'center':('',''),'low':('_lo','_hi'),'high':('_hi','_lo')}[edge]
        n2o=difference_at('n2o_ppb',t+lag,gb)-offset_ppb
        ice=difference_at('ice_cm3',t,ib)
        selected=n2o>=gate
        gate_rows.append(dict(spectrum=label,gate_ppb=gate,lag_s=lag,offset_ppb=offset_ppb,edge=edge,
            selected_seconds=selected.sum()*.25,fraction_duration=selected.mean(),
            fraction_integrated_ice=ice[selected].sum()/ice.sum(),
            ice_per_tracer=ice[selected].sum()/n2o[selected].sum() if selected.any() else np.nan))
gates=pd.DataFrame(gate_rows)
gates.to_csv(ROOT/'tracer-gates.csv',index=False,float_format='%.5f')
print(gates[(gates.edge=='center') & (gates.lag_s==0) & (gates.offset_ppb==0)].to_string(index=False))

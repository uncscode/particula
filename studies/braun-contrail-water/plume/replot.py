# %%
"""Plot retained observational bounds and independent physical challenges."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.facecolor':'white','savefig.facecolor':'white'})
blue='#176381'
ochre='#b65c12'
ink='#212d35'
green='#247953'

def bounds():
    frame=pd.read_csv(ROOT.parent/'spectra'/'bounds.csv')
    frame=frame[(frame.intervals_per_bin==128)]
    fig,ax=plt.subplots(figsize=(7.4,2.9),layout='constrained')
    bins=pd.read_csv(ROOT.parent/'spectra'/'bins.csv')
    for y,(tag,col) in enumerate(zip(['green','orange','blue'],[green,ochre,blue])):
        z=bins[bins.color==tag]
        mid=z.aei_per_kg.iloc[0]*917*np.pi/6*1e-18*np.sum(z.number_fraction*(z.lower_um*z.upper_um)**1.5)
        for scenario,tol,width,shade in [('overlap','0.05',2,'#878e91'),('ink','0.0',7,col)]:
            subset=frame[(frame.color==tag)&(frame.scenario==scenario)&(frame.effective_tolerance_um.astype(str)==tol)]
            v=subset.mass_kg_kg
            assert len(v)==2
            ax.plot([v.min(),v.max()],[y,y],lw=width,c=shade,solid_capstyle='butt')
        ax.scatter(mid,y,s=36,c='white',edgecolor=ink,zorder=4)
    ax.axvline(8.938,ls='--',lw=1.5,c=ink)
    ax.text(9.25,2.35,'Emitter water 8.938',ha='left',va='center',color=ink)
    ax.set(ylim=(-.5,2.63),xlim=(0,28),yticks=[0,1,2],
           yticklabels=['20:38:14','20:34:53','20:28:59'],ylabel='Flight time (UTC)',
           xlabel='Detected ice mass (kg / equivalent kg of hydrogen)')
    ax.grid(axis='x',alpha=.17)
    fig.savefig(ROOT/'flight-bounds.png',dpi=170)
    plt.close(fig)

def transfer_figure():
    grid=pd.read_csv(ROOT/'grid.csv.gz')
    sel=grid[(grid.T_K==230.5)&(grid.tracer_fraction_of_centerline==1)&(grid.uptake_scale==1)&
             (grid.AEI_kg_inv==3.8e15)&(grid.model==0)]
    pair=pd.read_csv(ROOT/'paired-spectra.csv')
    pair=pair[(pair.large_initial_um==10)&(pair.alpha==1)].sort_values('RHi')
    fig,(a,b)=plt.subplots(1,2,figsize=(8.4,3.25),layout='constrained')
    for rh,label,c in [(1,'100%',blue),(1.03,'103%',green),(1.12,'112%',ochre)]:
        row=sel[sel.ambient_RHi==rh]
        a.plot(100*row.age_s,row.D30_um,'o-',ms=4,lw=1.6,label=label,c=c)
    a.set(xlabel='Distance behind emitter (m)',ylabel='Cubic-mean diameter (µm)',ylim=(1.1,4.3))
    a.axhline(4,c='#686e72',lw=1,ls='--')
    a.set_title('Initially equal-size ice crystals',fontsize=11)
    a.legend(title='Ambient ice RH',fontsize=8,title_fontsize=8,frameon=False)
    x=np.arange(3)
    b.bar(x,pair.mass*(1-pair.tail_mass),color=blue,label='Initially smaller class')
    b.bar(x,pair.mass*pair.tail_mass,bottom=pair.mass*(1-pair.tail_mass),color=ochre,label='Initially 10 µm')
    b.set(xticks=x,xticklabels=['100%','103%','112.35%'],xlabel='Ambient ice RH',ylabel='Ice mass (kg / equivalent kg H₂)',ylim=(0,135))
    b.set_title('Same two starting sizes, at 15 s',fontsize=11)
    for j,r in enumerate(pair.itertuples()):
        b.text(j,r.mass+3,f'{r.D32:.2f} µm',ha='center',fontsize=8)
    b.legend(fontsize=8,frameon=False,loc='upper left')
    fig.savefig(ROOT/'plume-comparison.png',dpi=170)
    plt.close(fig)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bounds-only", action="store_true", help="Draw the flight bounds from the measured size tables.")
    args = parser.parse_args()
    bounds()
    if not args.bounds_only:
        transfer_figure()

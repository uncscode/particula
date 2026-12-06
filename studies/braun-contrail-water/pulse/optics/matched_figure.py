"""Trace two physical crystal populations through an identical optical instrument."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.special import ndtr
from optical_operator import HERE, load_response, forward
from pulse_predictions import index_edges, published_edges


def main():
    grid, signal, edges, cuts=load_response("water")
    obs, fraction=published_edges()
    idx=index_edges(edges,obs)
    from refined_refit import run, KEYS
    members=pd.read_csv(HERE/"refined-members.csv").query('criterion=="equal native channels"')
    key=["bank","template_id"]
    actual=members[key].drop_duplicates().merge(pd.read_csv(HERE/"refined-inputs.csv"),on=key).reset_index(drop=True)
    _,raw,_=run(actual[KEYS],256,16384,"cuda")
    position=dict(zip(zip(actual.bank,actual.template_id),actual.index))
    figure_data=[]
    masses=pd.read_csv(HERE/"refined-profiles.csv").query('criterion=="equal native channels"').set_index("extremum")
    fig,axes=plt.subplots(1,3,figsize=(13.4,4.0),layout="constrained")
    color=["#087e83","#9e4c15"]
    axes[2].stairs(fraction,obs,color="#262c35",lw=4,alpha=.48,label="Flight measurement")
    for (which,part),c,ls in zip(members.groupby("extremum",sort=False),color,["-","--"]):
        ds=[];ns=[]
        for r in part.itertuples():
            index=position[r.bank,r.template_id]
            n=raw["ice_count_per_kg"][index]*r.source_fraction
            ok=n>0
            ds.append(raw["ice_diameter_um"][index,ok])
            ns.append(n[ok])
        d=np.concatenate(ds);n=np.concatenate(ns)
        pulse=np.interp(np.log(d),np.log(grid),np.log(signal))
        broad=np.log(cuts[index_edges(edges,obs[fraction.argmax():fraction.argmax()+2])])
        band=ndtr((broad[1]-pulse)/.05)-ndtr((broad[0]-pulse)/.05)
        bins=np.linspace(.55,3.95,69)
        phy=np.histogram(d,bins=bins,weights=n*band)[0]/np.dot(n,band)
        label=f"{masses.loc[which,'mass_kg_per_kg']:.2f} kg ice"
        figure_data.extend((which,len(actual),l,r,v) for l,r,v in zip(bins[:-1],bins[1:],phy))
        axes[0].stairs(phy,bins,label=label,color=c,linestyle=ls,lw=2)
        out=forward(d,n,grid,signal,cuts[idx])[1:-1]
        axes[2].stairs(out/out.sum(),obs,color=c,linestyle=ls,lw=1.7,label=label)
    pd.DataFrame(figure_data,columns=["mass_bound","distinct_trajectories","left_um","right_um","broad_count_fraction"]).to_csv(
        HERE/"matched-figure-data.csv",index=False,float_format="%.12g")
    ax=axes[1]
    keep=(grid>=1)&(grid<=3.4)
    ax.plot(grid[keep],signal[keep],color="#254b62",lw=2.2)
    threshold=cuts[index_edges(edges,[2.])][0]
    ax.axhline(threshold,color="#97583b",ls="--",label="Modeled 2 µm cut",lw=1.3)
    hit=pd.read_csv(HERE/"crossings.csv").query('calibration=="water" and label_um==2')
    ax.scatter(hit.physical_crossing_um,np.full(len(hit),threshold),color="#97583b",s=30,zorder=4)
    ax.set(xlabel="Physical ice diameter (µm)",ylabel="Collected scattering area (µm²)")
    axes[0].set(xlabel="Physical ice diameter (µm)",ylabel="Share per 0.05 µm interval")
    axes[2].set(xscale="log",xlim=(.49,50),xlabel="Reported channel diameter (µm)",ylabel="Share per reported channel")
    axes[2].set_xticks([.5,1,2,5,10,20,50],["0.5","1","2","5","10","20","50"])
    for a,title in zip(axes,["Crystals in the broad channel","Light reaching the detector","What the chase aircraft reports"]):
        a.set_title(title,fontsize=12,loc="left",weight="bold",pad=10)
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",alpha=.16)
        a.legend(frameon=False,fontsize=9,loc="upper right" if a!=axes[1] else "upper left")
    for a in (axes[0],axes[2]):
        a.yaxis.set_major_formatter(PercentFormatter(1,0));a.set_ylim(bottom=-.015)
    fig.savefig(HERE/"matched-optical-populations.png",dpi=200)
    plt.close(fig)

if __name__=="__main__":
    main()

# %% Replot the extracted signals without rerunning the moment or plume models.
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
a=pd.read_csv(ROOT/'figure7-digitized.csv')
series=a.interpolate(limit_area='inside')
clock=a.seconds_after_2020_utc
events=[('Blue · 20:28:59',539,(537,586),(522,535),(591,609)),
        ('Orange · 20:34:53',893,(861,917),(839,847),(922,942)),
        ('Green · 20:38:14',1094,(1092,1198),(1061,1084),(1204,1219))]
fig,axes=plt.subplots(2,3,figsize=(10.2,4.7),sharey='row',layout='constrained')
for i,(label,time,window,left,right) in enumerate(events):
    take=(clock>=window[0]-6)&(clock<=window[1]+6)
    for row,(channel,ylabel,col) in enumerate([('ice_cm3','Excess ice (cm⁻³)','#aa2d34'),
                                               ('n2o_ppb','Excess N₂O (ppbv)','#594395')]):
        ax=axes[row,i]
        l,r=[a.loc[clock.between(*iv),channel].median() for iv in (left,right)]
        bg=np.interp(clock,[np.mean(left),np.mean(right)],[l,r])
        y=series[channel]-bg
        ax.axvspan(window[0]-time,window[1]-time,color='#efefec',alpha=.9,zorder=0)
        ax.axvline(0,color='#515151',ls=':',lw=1.2)
        if row: ax.axhline(8,color='#7e572d',ls='--',lw=1)
        ax.plot(clock[take]-time,y[take],color=col,lw=1.5)
        ax.set_xlim(window[0]-time-6,window[1]-time+6)
        ax.spines[['top','right']].set_visible(False)
        if i==0: ax.set_ylabel(ylabel)
        if not row: ax.set_title(label)
        if row: ax.set_xlabel('Seconds from spectrum label')
fig.savefig(ROOT/'passages.png',dpi=150)

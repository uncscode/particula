"""Digitize the Fig 2b printed square centers, then estimate the dry large mode."""
import csv
import re
import sys
import xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
with TemporaryDirectory() as temp:
    svg=Path(temp)/'page.svg'
    run(['pdftocairo','-f','7','-l','7','-svg',sys.argv[1],str(svg)],check=True)
    paths=ET.parse(svg).getroot().iter('{http://www.w3.org/2000/svg}path')
    points=[]
    for path in paths:
        d=path.get('d','')
        if d.count('L')!=3 or ' Z M ' not in d:
            continue
        coord=np.array([float(x) for x in re.findall(r'[-]?[\d.]+',d.split(' Z M ')[0])]).reshape(-1,2)
        if len(coord)!=4 or not np.all((np.ptp(coord,axis=0)>3.73)&(np.ptp(coord,axis=0)<3.78)):
            continue
        x,y=np.mean(coord,axis=0)
        if 99.6<=x<=242.22 and 164.5<=y<=220.4:
            diameter_nm=100*10**((x-158.246094)/(242.214844-158.246094))
            density=(220.117188-y)/ (220.117188-203.019531)
            points.append((diameter_nm,max(0,density)))
points=np.array(sorted(points))
assert np.all(np.diff(points[:,0])>0)
np.savetxt(sys.argv[2],points,delimiter=',',header='mobility_diameter_nm,normalized_number_per_log10_diameter',comments='',fmt='%.8g')
# Assign right/left around mode minimum. Infer relative bin widths from bin centers.
for lo in [140,160,180,200]:
    D,density=points.T
    weights=density*np.gradient(np.log10(D))
    for label in ['all','large']:
        choose = (D>lo) if label=='large' else (D>0)
        d,w=D[choose],weights[choose]; cumulative=(np.cumsum(w)-w/2)/w.sum()
        print(lo,label,'n bins',len(d),'fraction', round(w.sum()/weights.sum(),4),'q50/90/93.71/95 diameters (nm)',np.round(np.interp([.5,.9,.9371,.95],cumulative,d),1))

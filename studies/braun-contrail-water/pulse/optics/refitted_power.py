"""Prospective two-pulse-cut counting test on three optically refitted histories."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from optical_operator import HERE, forward, load_response
from pulse_predictions import CALIBRATIONS, HISTORIES, index_edges, published_edges, power


def populations(directory):
    frame=pd.read_csv(directory / "refit-native-members.csv")
    frame=frame[frame.case.isin(HISTORIES)]
    if "calibration" in frame: frame=frame.query('calibration=="water"')
    parts={h:[] for h in HISTORIES}
    for bank,members in frame.groupby("bank"):
        with np.load(HERE.parents[1] / "parcel/physics" / f"{bank}.npz") as a:
            for r in members.itertuples():
                d,n=a["ice_diameter_um"][r.template_id],a["ice_count_per_kg"][r.template_id]
                ok=n>0
                parts[r.case].append((d[ok],n[ok]*r.source_fraction))
    return parts


def main(directory):
    source=populations(directory)
    observed, expected=published_edges()
    mode=expected.argmax()
    rows=[]
    for cal in CALIBRATIONS:
        grid,signal,edges,thresholds=load_response(cal,directory)
        ix=index_edges(edges,[observed[mode],1.5,2.,observed[mode+1]])
        labelcuts=thresholds[ix]
        rawcuts=np.geomspace(labelcuts[0],labelcuts[-1],4)
        for h in HISTORIES:
            d=np.concatenate([dn[0] for dn in source[h]])
            n=np.concatenate([dn[1] for dn in source[h]])
            for design,cuts in [("diameter labels",labelcuts),("log amplitude thirds",rawcuts)]:
                for gain in np.linspace(.9,1.1,9):
                    for sd in (0.,.025,.05,.075,.1):
                        p=forward(d,n,grid,signal,cuts,gain=gain,noise=sd)[1:-1]
                        rows.append((design,cal,h,gain,sd,cuts[1],cuts[2],p.sum(),
                                     sum(p[1:])/sum(p),p[2]/sum(p)))
    df=pd.DataFrame(rows,columns=["cut_choice","calibration","history","pulse_gain","log_pulse_sd",
        "first_signal_um2","second_signal_um2","broad_per_kg","above_1p5_within_broad","above_2_within_broad"])
    # The numerical column names are shared with the earlier decision rule;
    # for the thirds design these stand for lower/upper pulse amplitudes.
    result=[]
    import tempfile
    for name,t in df.groupby("cut_choice"):
        with tempfile.TemporaryDirectory() as path:
            power(t,Path(path))
            r=pd.read_csv(Path(path)/"classification.csv")
        r["cut_choice"]=name
        result.append(r)
    pd.concat(result).to_csv(directory/"refitted-power.csv",index=False,float_format="%.12g")
    df.rename(columns={"above_1p5_within_broad":"above_lower_pulse_cut","above_2_within_broad":"above_upper_pulse_cut"}).to_csv(
        directory/"refitted-split-probabilities.csv",index=False,float_format="%.12g")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=HERE)
    main(p.parse_args().output)

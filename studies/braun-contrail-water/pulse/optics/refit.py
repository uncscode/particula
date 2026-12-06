"""Fit intact gas-conditioned parcel histories to CAS pulse channels."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import ndtr
from scipy.optimize import linprog
from optical_operator import load_response, forward

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from budget import gates
from response import BROAD, EDGES, OBS
from fit import get_bank

CALIBRATIONS = ("water", "ice", "water_wide", "ice_wide")
TARGET = OBS["orange"]["fraction"]
INDEX = OBS["orange"]["index"] / 1e15


def load_parcels():
    frames, blocks = [], []
    for tag in ("fine", "humidity", "history"):
        meta, raw = get_bank(tag)
        keep = np.flatnonzero(meta.spectrum == "orange")
        f = meta.iloc[keep].copy()
        f["bank"] = tag
        if "early_rhi" not in f:
            f["early_rhi"] = f.ambient_rhi
        f["frozen_water"] = raw["ice_kg"][keep]
        frames.append(f)
        blocks.append((raw["ice_diameter_um"][keep], raw["ice_count_per_kg"][keep] / 1e15))
    return pd.concat(frames, ignore_index=True), blocks


class Operator:
    """Sparse linear interpolation in log signal for each particle population."""
    def __init__(self, name, blocks, resolution=0.0005):
        self.grid, self.sig, self.edges, self.thresh = load_response(name)
        self.blocks = blocks
        # The physical response may fold back on itself. Only thresholds
        # ascend. Never invert scattering response at a physical diameter.
        assert np.all(np.diff(self.thresh) >= 0) and np.all(np.diff(self.edges)>0)
        self.parents = np.searchsorted(EDGES, np.sqrt(self.edges[:-1]*self.edges[1:]))-1
        assert np.all((self.parents>=0)&(self.parents<20))
        assert all(np.any(np.isclose(self.edges, edge, rtol=1e-7)) for edge in [*EDGES,1.5,2.])
        self.cuts=np.log(self.thresh)
        self.axis=np.linspace(np.log(min(self.sig)),np.log(max(self.sig)),
                              1+int(np.ceil(np.log(max(self.sig)/min(self.sig))/resolution)))
        dx=self.axis[1]-self.axis[0]
        arrays=[]
        for d,n in blocks:
            r,j=np.nonzero(n>0)
            di=d[r,j]
            if np.any((di<self.grid[0])|(di>self.grid[-1])):
                raise ValueError('Occupied physical diameters outside supplied optical table')
            ell=np.interp(np.log(di),np.log(self.grid),np.log(self.sig))
            left=np.clip(np.floor((ell-self.axis[0])/dx).astype(int),0,len(self.axis)-2)
            frac=np.clip((ell-self.axis[left])/dx,0,1)
            A=sparse.coo_matrix((np.r_[n[r,j]*(1-frac),n[r,j]*frac],
                                 (np.tile(r,2),np.r_[left,left+1])),shape=(len(n),len(self.axis)))
            arrays.append(A.tocsr())
        self.W=sparse.vstack(arrays,format='csr')
        self.active=np.unique(self.W.indices)
        self.W=self.W[:,self.active]
        self.axis=self.axis[self.active]

    def project(self,gain=1.,noise=.05,subdivisions=32,native_moments=False):
        # Integrate per-segment moments on the indicated-diameter scale.
        # P(cut_i <= amplitude < cut_j) is exact at channel boundaries.
        mu=self.axis+np.log(gain)
        cdf=ndtr((self.cuts[None,:]-mu[:,None])/noise)
        segments=np.diff(cdf)
        hist=np.zeros((len(mu),20))
        for k,parent in enumerate(self.parents): hist[:,parent]+=segments[:,k]
        b=self.parents==BROAD
        mid=np.sqrt(self.edges[:-1]*self.edges[1:])
        split=np.stack([segments[:, b & (mid>=x)].sum(1) for x in (1.5,2.)],axis=1)
        M=np.zeros((len(mu),2))
        # Composite midpoint integration in log reported diameter; evaluate
        # the pulse-height probability in each of the finer subdivisions.
        moment_mask=np.array([np.any(np.isclose(EDGES,z,rtol=1e-7)) for z in self.edges])
        moment_edges=self.edges[moment_mask] if native_moments else self.edges
        moment_cuts=self.cuts[moment_mask] if native_moments else self.cuts
        for j in range(len(moment_cuts)-1):
            if moment_cuts[j+1] == moment_cuts[j]:continue
            logD=np.linspace(np.log(moment_edges[j]),np.log(moment_edges[j+1]),subdivisions+1)
            u=np.linspace(moment_cuts[j],moment_cuts[j+1],subdivisions+1)
            # Only amplitudes near this threshold interval have nonzero mass.
            active=(mu>=u[0]-10*noise)&(mu<=u[-1]+10*noise)
            transition=np.diff(ndtr((u[None,:]-mu[active,None])/noise),axis=1)
            centers=np.exp(.5*(logD[1:]+logD[:-1]))
            M[active]+=transition@np.stack([centers**2,centers**3],axis=1)
        data=np.column_stack((hist,M,split,cdf[:,0],1-cdf[:,-1]))
        return self.W@data

    def verify(self,x,gain=1.,noise=.05):
        seen=0;max_error=0.
        for d,n in self.blocks:
            k=np.unique(np.linspace(0,len(n)-1,29,dtype=int))
            z=forward(d[k],n[k],self.grid,self.sig,self.thresh,gain,noise)
            h=np.zeros((len(k),20))
            for j,parent in enumerate(self.parents):h[:,parent]+=z[:,j+1]
            compare=np.column_stack((h,z[:,0],z[:,-1]))
            err=np.max(np.abs(compare-x[seen+k][:,[*range(20),24,25]])/np.maximum(n[k].sum(1)[:,None],1e-12))
            max_error=max(err,max_error)
            seen+=len(n)
        assert max_error<2e-5,max_error
        return max_error


class Fit:
    def __init__(self,meta,X,d32):
        n=self.n=len(meta)
        def pad(v): return np.r_[v,np.zeros(20)]
        N=X[:,:20].sum(1)
        bands,y=gates(meta)
        self.cap=y.allowed_TV
        self.eq=np.stack((pad(np.ones(n)),pad(N),pad(1/meta.tracer_excess_ppbv)))
        self.b_eq=np.array([1.,INDEX,1/y.observed_N2O_ppbv])
        A=[];b=[]
        for vals,measure,lo,hi in bands:
            scaled=measure/measure.mean()
            A.extend([pad((vals-hi)*scaled),pad((lo-vals)*scaled)]);b.extend([0.,0.])
        if d32=='exact':
            self.eq=np.vstack((self.eq,pad(X[:,21]-2.8*X[:,20])))
            self.b_eq=np.r_[self.b_eq,0.]
        elif d32:
            A.extend([pad(2.75*X[:,20]-X[:,21]),pad(X[:,21]-2.85*X[:,20])]);b.extend([0.,0.])
        for j in range(20):
            for sign in (-1.,1.):
                row=pad(sign*X[:,j]/INDEX);row[n+j]=-1
                A.append(row);b.append(sign*TARGET[j])
        self.A=np.stack(A);self.b=np.array(b)
        self.tv=np.r_[np.zeros(n),np.full(20,.5)]
        self.mass=pad(meta.frozen_water.to_numpy())

    def solve(self,goal='best',pinned=None):
        eq,eq_b=self.eq,self.b_eq
        if pinned is not None:
            eq=np.vstack([eq,self.mass]);eq_b=np.r_[eq_b,pinned]
        A,b=self.A,self.b
        if goal!='best':
            A=np.vstack([A,self.tv]);b=np.r_[b,self.cap]
        obj={'best':self.tv,'low':self.mass,'high':-self.mass}[goal]
        res=linprog(obj,A_ub=A,b_ub=b,A_eq=eq,b_eq=eq_b,method="highs",bounds=(0,None),
                    options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not res.success:
            if res.status==2:return None
            raise ValueError(res.message)
        w=np.clip(res.x[:self.n],0,None);w/=sum(w)
        return w


def metric(w,X,m):
    z=w@X;h=z[:20];prob=h/h.sum()
    return dict(TV=np.abs(prob-TARGET).sum()/2,apparent_index=h.sum()*1e15,
                optical_D32=z[21]/z[20],mass_kg_per_kg=w@m.frozen_water,
                fraction_ge1p5=z[22]/h[BROAD],fraction_ge2=z[23]/h[BROAD],
                underflow_per_kg=z[24]*1e15,overflow_per_kg=z[25]*1e15,
                support=int(np.count_nonzero(w>1e-10)),
                harmonic_N2O_ppbv=1/(w@(1/m.tracer_excess_ppbv.to_numpy())))


def save(name,data):
    pd.DataFrame(data).to_csv(HERE/f'refit-{name}.csv',index=False,float_format='%.11g')


def main():
    m,blocks=load_parcels();summaries=[];channels=[];members=[]; checks=[];sensitivity=[]
    for cal in CALIBRATIONS:
        print(cal,flush=True)
        op=Operator(cal,blocks)
        X=op.project();Xfine=op.project(subdivisions=64)
        err=op.verify(X)
        checks.append(dict(calibration=cal,trajectories=len(X),direct_rows=87,max_count_fraction_error=err,
                max_relative_M2_refinement=np.max(abs(X[:,20]-Xfine[:,20])/np.maximum(Xfine[:,20],1e-6)),
                max_relative_M3_refinement=np.max(abs(X[:,21]-Xfine[:,21])/np.maximum(Xfine[:,21],1e-6)),
                coincident_cuts=np.count_nonzero(np.diff(op.thresh)==0)))
        fits={}
        for d32 in [False,True]:
            fit=Fit(m,Xfine,d32)
            for case in ['best','low','middle','high']:
                if case=='best':
                    w=fit.solve()
                    if w is None:
                        summaries.append(dict(calibration=cal,rounded_D32=d32,case=case,passes=False));break
                    z=metric(w,Xfine,m);best=z['TV']
                else:
                    if best>fit.cap+1e-8:break
                    if case=='low':
                        lo=fit.solve('low');hi=fit.solve('high')
                        if lo is None or hi is None:raise RuntimeError('Missing extrema')
                    w={'low':lo,'high':hi}.get(case)
                    if case=='middle':w=fit.solve(pinned=.5*((lo+hi)@m.frozen_water))
                    if w is None:raise ValueError('Missing midpoint witness')
                    z=metric(w,Xfine,m)
                key=dict(calibration=cal,rounded_D32=d32,case=case)
                summaries.append(dict(**key,passes=z['TV']<=fit.cap+1e-7,**z))
                v=w@Xfine
                for j,(l,r) in enumerate(zip(EDGES[:-1],EDGES[1:])):
                    pred=v[j]/v[:20].sum()
                    channels.append(dict(**key,lower_um=l,upper_um=r,observed=TARGET[j],predicted=pred,
                                         residual=pred-TARGET[j],predicted_per_kg=v[j]*1e15))
                if case=='best':continue
                fits[(d32,case)]=w
                for i in np.flatnonzero(w>1e-10):
                    a=m.iloc[i];h=Xfine[i,BROAD]
                    members.append(dict(**key,bank=a.bank,template_id=a.template_id,source_fraction=w[i],
                        family=a.family,age_s=a.age_s,early_RHi_pct=100*a.early_rhi,
                        ambient_RHi_pct=100*a.ambient_rhi,seed_cm3=a.seed_cm3,
                        broad_count_per_kg=h*1e15,below1p5_per_kg=(h-Xfine[i,22])*1e15,
                        between1p5and2_per_kg=(Xfine[i,22]-Xfine[i,23])*1e15,
                        ge2_per_kg=Xfine[i,23]*1e15))
        for gain in [.9,1.,1.1]:
            for noise in [.02,.05,.10]:
                xs=Xfine if (gain,noise)==(1.,.05) else op.project(gain,noise)
                for (gate,case),w in fits.items():
                    sensitivity.append(dict(calibration=cal,rounded_D32=gate,case=case,
                                            signal_gain=gain,signal_log_sd=noise,**metric(w,xs,m)))
        for kind,rows in [('summary',summaries),('channels',channels),('members',members),('sensitivity',sensitivity),('verification',checks)]:
            save(kind,rows)
if __name__=='__main__':
    main()

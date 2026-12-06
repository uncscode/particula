# %% Conditional water mass under a prospective optical split.
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import beta

ROOT=Path(__file__).resolve().parent
INVERSE=ROOT.parent/'parcel/inverse'
sys.path.insert(0,str(INVERSE))
from response import BROAD,OBS,ICE
from terminal import fields
from witnesses import templates

def binomial_interval(k,n=64,alpha=.05):
    low=0. if k==0 else beta.ppf(alpha/2,k,n-k+1)
    high=1. if k==n else beta.ppf(1-alpha/2,k+1,n-k)
    return low,high

def contaminated(lo,hi):
    return max(0.,(lo-.2)/.8),min(1.,hi/.8)

def gates(meta):
    v,n,wat,rhi=fields(meta)
    # Stored observational bounds of the registered orange passage.
    y=pd.read_csv(INVERSE/'gas-witnesses.csv')
    y=y.query("gate=='joint temperature accuracy' and added_engine_ppmv==0").iloc[0]
    return ([(meta.ambient_rhi.to_numpy()*100,v,y.ambient_RHi_target-1,y.ambient_RHi_target+1),
             (wat,n,y.Waran_lo,y.Waran_hi),
             (meta.temperature_K.to_numpy(),v,y.T_graph_lo-1,y.T_graph_hi+1),
             (rhi,v,y.inplume_RHi_lo,y.inplume_RHi_hi)],y)

class Budget:
    def __init__(self,frame,op,tv_cap=None):
        n=len(frame);nb=20
        self.n=n;self.nb=nb;self.op=op
        p=OBS['orange']['fraction'];index=OBS['orange']['index']/1e15;ed=OBS['orange']['ED']
        self.N=op[:,:nb].sum(1);self.mass=op[:,-1]*ICE*1e15
        extra,y=gates(frame)
        tv=y.allowed_TV if tv_cap is None else tv_cap
        # Variables w: source-mass mixture fractions, then dimensionless t=1/g
        # for ice sampling enhancement g, and bin count discrepancy slacks.
        def padded(a,t=0.):return np.r_[a,t,np.zeros(nb)]
        eq=[padded(np.ones(n)),padded(self.N,-index),padded(op[:,-4]-ed*op[:,-5]),
            padded(1/frame.tracer_excess_ppbv.to_numpy())]
        self.eq=np.array(eq);self.eq_y=[1.,0.,0.,1/y.observed_N2O_ppbv]
        ub=[];b=[]
        for values,measure,lo,hi in extra:
            scaled=measure/np.mean(measure)
            ub.extend([padded(scaled*(values-hi)),padded(scaled*(lo-values))]);b.extend([0.,0.])
        for j in range(nb):
            for sign in (-1,1):
                row=padded(sign*(op[:,j]-p[j]*self.N))
                row[n+1+j]=-1;ub.append(row);b.append(0.)
        tv_row=padded(-2*tv*self.N);tv_row[n+1:]=1.;ub.append(tv_row);b.append(0.)
        self.ub=np.array(ub);self.ub_y=b;self.mass_obj=padded(self.mass)
        self.high=op[:,-2];self.broad=op[:,BROAD]

    def run(self,lo,hi,gain_lo,gain_hi,objective,cap_water=False):
        n=self.n;nb=self.nb
        # Scale a conditional probability bound by the varying number in the
        # measured channel. The prespecified shape constraint keeps it >0.
        ub=np.vstack((self.ub,np.r_[lo*self.broad-self.high,0.,np.zeros(nb)],
                      np.r_[self.high-hi*self.broad,0.,np.zeros(nb)]))
        rhs=self.ub_y+[0.,0.]
        if cap_water:
            ub=np.vstack((ub,self.mass_obj))
            rhs.append(8.938)
        objective_vector=self.mass_obj*({'min':1.,'max':-1.,'feasible':0.}[objective])
        kwargs=dict(A_eq=self.eq,b_eq=self.eq_y,A_ub=ub,b_ub=rhs,
            bounds=[(0,None)]*n+[(1/gain_hi,1/gain_lo)]+[(0,None)]*nb)
        res=linprog(objective_vector,**kwargs,method='highs',
            options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not res.success and res.status not in (2,):
            res=linprog(objective_vector,**kwargs,method='highs-ipm',
                options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8,
                         'ipm_optimality_tolerance':1e-10})
        if not res.success and res.status != 2:
            # Near attainable split endpoints a second simplex pivot strategy
            # avoids an indeterminate HiGHS feasibility status.
            for presolve in [False,True]:
                res=linprog(objective_vector,**kwargs,method='highs-ds',
                    options={'presolve':presolve,'simplex_dual_edge_weight_strategy':'devex',
                        'primal_feasibility_tolerance':1e-7,'dual_feasibility_tolerance':1e-8})
                if res.success or res.status==2:break
        if not res.success:
            if res.status==2:return None
            # Verify unattainability independently by relaxing the two split
            # rows and bounding their residual over the original feasible set.
            unconstrained=dict(kwargs,A_ub=self.ub,b_ub=self.ub_y)
            for residual in (lo*self.broad-self.high,self.high-hi*self.broad):
                obj=np.r_[residual,0.,np.zeros(nb)]
                relaxed=linprog(obj,**unconstrained,method='highs')
                if relaxed.success and relaxed.fun>1e-7:return None
            raise ValueError(f'{lo=}, {hi=}, {gain_lo=}, {gain_hi=}, {objective=}, {res.message}')
        assert np.max(np.abs(self.eq@res.x-np.asarray(self.eq_y)))<2e-6
        assert np.max(ub@res.x-np.asarray(rhs))<2e-6
        w=np.maximum(res.x[:n],0.);w/=w.sum()
        fit=w@self.op;g=1/res.x[n]
        split=fit[-2]/fit[BROAD]
        assert lo-1e-5<=split<=hi+1e-5
        assert abs(fit[:nb].sum()*g-2.5)<1e-5
        return float(w@self.mass),float(g),float(split)

    def max_split_below_budget(self,glo,ghi):
        # Charnes-Cooper: divide every original variable by broad count,
        # introduce its reciprocal u and normalize the broad bin to one.
        n=self.n;nb=self.nb
        eq=np.column_stack((self.eq,-np.asarray(self.eq_y)))
        eq=np.vstack((eq,np.r_[self.broad,0.,np.zeros(nb),0.]))
        ub=np.column_stack((self.ub,-np.array(self.ub_y)))
        glo_row=np.zeros(ub.shape[1]);glo_row[n]=-1.;glo_row[-1]=1/ghi
        ghi_row=np.zeros(ub.shape[1]);ghi_row[n]=1.;ghi_row[-1]=-1/glo
        ub=np.vstack((ub,np.r_[self.mass_obj,-8.938],glo_row,ghi_row))
        obj=np.r_[-self.high,0.,np.zeros(nb),0.]
        res=linprog(obj,A_eq=eq,b_eq=np.r_[np.zeros(len(self.eq)),1.],
            A_ub=ub,b_ub=np.zeros(len(ub)),bounds=(0,None),method='highs',
            options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not res.success:
            raise ValueError(res.message)
        w=res.x[:n]/res.x[-1]
        value=(w@self.high)/(w@self.broad)
        assert w@self.mass<=8.938+1e-6 and abs(value+res.fun)<1e-7
        return value,-res.fun

def run():
    rows=[];bounds=[];targets=[]
    restart='--resume' in sys.argv
    if restart:
        rows=pd.read_csv(ROOT/'budget-profiles.csv').to_dict(orient='records')
        bounds=pd.read_csv(ROOT/'budget-cutoffs.csv').to_dict(orient='records')
    truth=pd.read_csv(INVERSE/'gas-witnesses.csv').query("gate=='joint temperature accuracy' and added_engine_ppmv==0")
    for item in truth.itertuples():
        q=item.fraction_at_least_2_in_broad
        k=int(np.rint(64*q));a,b=binomial_interval(k)
        limits=[('exact',q,q),('64 independent',a,b),
                ('20 percent off-target',*contaminated(q,q)),
                ('64 plus off-target',*contaminated(a,b))]
        targets.append((item.witness,q,k,limits))
    for sig in [.04,.08]:
        for scale in [1.,.95,1.05,.9,1.1]:
            if restart and any(row['optical_scale']==scale and row['optical_log_sd']==sig for row in bounds):
                continue
            print('Processing optical scale and log SD',scale,sig,flush=True)
            m,op=templates(['fine','humidity','history'],scale,sig)
            ix=np.flatnonzero(m.spectrum=='orange')
            budget=Budget(m.iloc[ix],op[ix])
            for gain,lo_g,hi_g in [('fixed',1.,1.),('25 percent',.8,1.25),('factor two',.5,2.)]:
                for label,q,k,limits in targets:
                    for design,lo,hi in limits:
                        # Exact same inequalities at lo=hi, rounded D32 remains
                        # the study's fixed nominal 2.80-um moment.
                        mn=budget.run(lo,hi,lo_g,hi_g,'min')
                        mx=budget.run(lo,hi,lo_g,hi_g,'max') if mn is not None else None
                        if mn is not None and mx is None:raise ValueError('partial LP solution')
                        rows.append(dict(engine_ppmv=0,case=label,split_model=q,successes64=k,design=design,
                            fraction_lo=lo,fraction_hi=hi,optical_scale=scale,optical_log_sd=sig,count_gain=gain,
                            feasible=mn is not None,mass_lo=None if mn is None else mn[0],mass_hi=None if mx is None else mx[0],
                            gain_at_low=None if mn is None else mn[1],gain_at_high=None if mx is None else mx[1],
                            allows_exhaust_only=mn is not None and mn[0]<=8.938+1e-7))
                z0=budget.run(0.,1.,lo_g,hi_g,'min')
                z1=budget.run(0.,1.,lo_g,hi_g,'max') if z0 is not None else None
                low,high=budget.max_split_below_budget(lo_g,hi_g) if z0 and z0[0]<=8.938+1e-8 else (np.nan,np.nan)
                bounds.append(dict(optical_scale=scale,optical_log_sd=sig,count_gain=gain,
                        prior_mass_lo=None if z0 is None else z0[0],prior_mass_hi=None if z1 is None else z1[0],
                        closure_possible=np.isfinite(high),maximum_split_lower=low,maximum_split_upper=high))
            pd.DataFrame(rows).to_csv(ROOT/'budget-profiles.csv',index=False,float_format='%.11g')
            pd.DataFrame(bounds).to_csv(ROOT/'budget-cutoffs.csv',index=False,float_format='%.11g')
if __name__=='__main__':
    run()

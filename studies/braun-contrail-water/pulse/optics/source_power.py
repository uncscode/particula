"""Calibrate an independent raw-pulse test against the composite water-budget null."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import ndtr
from scipy.stats import binom
from refit import HERE, Operator, Fit, BROAD, EDGES, load_parcels
from pulse_predictions import CALIBRATIONS, HISTORIES

BUDGET=8.938
K=8


class BudgetNull:
    """Maximum conditional raw-cell fraction over all qualifying budget mixtures."""
    def __init__(self, meta, X, raw):
        f=Fit(meta,X,"exact")
        self.n=f.n
        A=np.vstack((f.A,f.tv,f.mass))
        b=np.r_[f.b,f.cap,BUDGET]
        # Charnes–Cooper: multiply weights and all constraints by 1/broad count.
        self.A=np.column_stack((A,-b))
        self.E=np.vstack((np.column_stack((f.eq,-f.b_eq)),np.r_[X[:,BROAD],np.zeros(21)]))
        self.rhs=np.r_[np.zeros(len(f.eq)),1.]
        self.raw=raw
        self.original=(A,b,f.eq,f.b_eq,X[:,BROAD])

    def discriminant(self, target):
        # Dual of minimum L1 distance in the eight conditional pulse fractions.
        # The gradient towards the alternative defines a [0,1] score. A future
        # pulse is kept with that probability, giving an exact binomial test.
        cost=np.r_[np.zeros(self.A.shape[1]),np.ones(K)]
        plus=np.column_stack((self.raw.T,np.zeros((K,21))))
        A=np.vstack((np.pad(self.A,((0,0),(0,K))),np.column_stack((plus,-np.eye(K))),
                     np.column_stack((-plus,-np.eye(K)))))
        b=np.r_[np.zeros(len(self.A)),target,-target]
        E=np.pad(self.E,((0,0),(0,K)))
        r=linprog(cost,A_ub=A,b_ub=b,A_eq=E,b_eq=self.rhs,method="highs",
                  bounds=(0,None),options={"primal_feasibility_tolerance":1e-9})
        if not r.success:raise RuntimeError(r.message)
        if r.fun<1e-8:return np.zeros(K)
        gradient=r.ineqlin.marginals[-2*K:-K]-r.ineqlin.marginals[-K:]
        return np.clip((gradient-gradient.min())/np.ptp(gradient),0,1)

    def ceiling(self,weights):
        cost=np.r_[-self.raw@weights,np.zeros(21)]
        r=linprog(cost,A_ub=self.A,b_ub=np.zeros(len(self.A)),A_eq=self.E,b_eq=self.rhs,
                  method="highs",bounds=(0,None),options={"primal_feasibility_tolerance":1e-9,
                  "dual_feasibility_tolerance":1e-9})
        if r.status==2:return np.nan
        if not r.success:
            A,b,E,e,broad=self.original
            p=.5
            score=self.raw@weights
            for _ in range(20):
                trial=linprog(np.r_[p*broad-score,np.zeros(20)],A_ub=A,b_ub=b,A_eq=E,b_eq=e,
                              method="highs-ipm",bounds=(0,None))
                if trial.status==2:return np.nan
                if not trial.success:raise RuntimeError(f"{r.message}; {trial.message}")
                w=trial.x[:self.n]
                updated=(w@score)/(w@broad)
                if abs(updated-p)<1e-8: return np.clip(updated,0,1)
                p=updated
            raise RuntimeError("Fractional support search did not converge")
        return np.clip(-r.fun,0,1)


def conditions(op,meta,gain,sd):
    X=op.project(gain,sd,256,True)
    ends=[np.argmin(abs(op.edges-x)) for x in EDGES[BROAD:BROAD+2]]
    cuts=np.linspace(op.cuts[ends[0]],op.cuts[ends[1]],K+1)
    raw=op.W@np.diff(ndtr((cuts[None,:]-op.axis[:,None]-np.log(gain))/sd))
    np.testing.assert_allclose(raw.sum(1),X[:,BROAD],rtol=1e-7,atol=1e-9)
    return BudgetNull(meta,X,raw),raw


def main():
    meta,blocks=load_parcels()
    source=pd.read_csv(HERE/"refit-native-members.csv")
    W=np.array([meta[["bank","template_id"]].merge(source[source.case==h],on=["bank","template_id"],
               how="left").source_fraction.fillna(0).to_numpy() for h in HISTORIES])
    nominal,raw=conditions(Operator("water",blocks),meta,1.,.05)
    fractions=W@raw
    fractions/=fractions.sum(1,keepdims=True)
    design=np.array([nominal.discriminant(q) for q in fractions])
    records=[]
    for cal in CALIBRATIONS:
        print(cal,flush=True)
        op=Operator(cal,blocks)
        for gain in (.9,1.,1.1):
            for sd in (.02,.05,.1):
                model,raw=(nominal,nominal.raw) if (cal,gain,sd)==("water",1.,.05) else conditions(op,meta,gain,sd)
                frac=W@raw
                for i,label in enumerate(HISTORIES):
                    ceiling=model.ceiling(design[i])
                    p=(frac[i]@design[i])/frac[i].sum()
                    records.append((label,cal,gain,sd,",".join(f"{v:.9g}" for v in design[i]),
                                   ceiling,p))
    table=pd.DataFrame(records,columns=["design_history","calibration","pulse_gain","log_sd","randomized_flag_probability_in_eight_cells",
                                       "max_flag_below_water_budget","flag_under_fixed_history"])
    table.to_csv(HERE/"source-power-calibrations.csv",index=False,float_format="%.12g")
    rows=[]
    for label,t in table.groupby("design_history"):
        primary=t.query('calibration=="water" and pulse_gain==1 and log_sd==.05')
        for name,s in [("known reference",primary),("36 optical settings",t)]:
            # Round outward for optimization precision. A model with no feasible
            # budget mixture supplies no null distribution.
            worst=min(1.,s.max_flag_below_water_budget.max()+1e-7)
            truth=s.flag_under_fixed_history.min()
            for n in (32,256,4096,65536):
                threshold=int(binom.ppf(.95,n,worst))+1
                rows.append((label,name,n,worst,truth,threshold,binom.sf(threshold-1,n,worst),
                             binom.sf(threshold-1,n,truth)))
    pd.DataFrame(rows,columns=["fixed_history","uncertainty","independent_broad_pulses","largest_null_fraction",
                   "smallest_alternative_fraction","reject_at_or_above","worst_null_rejection","worst_rejection_if_history_true"]).to_csv(
                   HERE/"source-power.csv",index=False,float_format="%.12g")


if __name__=="__main__":
    main()

# %% Flux-weighted streamline sampling of the 228 K chamber reconstruction.
from instrument import *
from numpy.polynomial.legendre import leggauss
from scipy.sparse import csr_matrix, vstack, eye, diags, hstack

def samples(walls,flow,correct,width,n,thermal):
    dc,dw,dgap=correct
    cold,warm=walls[:,0]+dc,walls[:,1]+dw
    gap=GAP+dgap;t=(cold+warm)/2
    mu=1.716e-5*(t/273.15)**1.5*(273.15+111)/(t+111)
    gamma=PRESSURE/(287.05*t)*9.80665*(gap/2)**2/(12*mu*t)
    ave=flow/60000/(2*np.pi*RADIUS*gap);conv=(warm-cold)*gamma
    node,weight=leggauss(n);weight=weight/2
    frac=.5+.5*width*node
    lo=np.full((len(t),n),-1.);hi=-lo
    for _ in range(48):
        z=(lo+hi)/2
        net=(1.5*ave*(z-z**3/3+2/3)+conv[:,None]*(z*z-1)**2/4)/(2*ave)
        lo=np.where(net<frac,z,lo);hi=np.where(net>=frac,z,hi)
    h=((lo+hi)/2+1)/2
    temp=cold[:,None]+h*(warm-cold)[:,None]
    sat=((1-h)*esi(cold[:,None])+h*esi(warm[:,None]))/esi(temp)
    return sat-thermal*(temp-228.),weight

def solve(b,f,sb,sf,w,pristine):
    # Unknowns are q*B at each attainable streamline humidity, plus q.
    # This uses an outer bound for the pristine contribution at each FD row.
    arr=np.vstack([sb,sf]);knot,idx=np.unique(arr,return_inverse=True)
    idx=idx.reshape(arr.shape);m=len(knot)
    row=np.repeat(np.arange(len(arr)),arr.shape[1])
    op=csr_matrix((np.tile(w,len(arr)),(row,idx.ravel())),shape=(len(arr),m))
    Blo=b[:,3]-b[:,4];Bhi=b[:,3]+b[:,4]
    quiet=b[:,3]<.001
    Blo[quiet]=0;Bhi[quiet]=.0013
    fhi=f[:,3]+f[:,4];flo=f[:,3]-f[:,4]
    # Allow the pristine component to add between zero and pristine*(1-q).
    # Nonincreasing qB constraints have negative adjacent forward differences.
    stack=vstack([op[:len(b)],-op[:len(b)],op[len(b):],-op[len(b):],
                  diags([np.ones(m-1),-np.ones(m-1)],[0,1],shape=(m-1,m)),
                  csr_matrix(([1.],([0],[m-1])),shape=(1,m))])
    qcol=np.r_[-Bhi,Blo,np.zeros(len(f)),np.full(len(f),pristine),np.zeros(m-1),-1]
    rhs=np.r_[np.zeros(2*len(b)),fhi,pristine-flo,np.zeros(m)]
    mat=hstack([stack,csr_matrix(qcol[:,None])],format='csr');obj=np.zeros(m+1);obj[-1]=1
    z=linprog(obj,A_ub=mat,b_ub=rhs,bounds=(0,1),method='highs')
    if z.status==2:return None
    assert z.success and max(mat@z.x-rhs)<1e-7
    return float(z.x[-1])

def run(out):
    import pandas as pd
    data=load();b=data['bare'];f=data['dried'];f=f[f[:,3]>=.001]
    cases=list(product([-.5,0,.5],[-.5,0,.5],[-.0008,0,.0008]))
    order=pd.read_csv(out/'instrument-order.csv')
    rows=[]
    for flow in [10.,12.5]:
        subset=order[(order.flow==flow)&order.within_error_rows]
        nominal=(13,13)
        # Highest weak ceilings, constant nominal settings and opposing wall offsets.
        chosen=list(dict.fromkeys([nominal,*list(subset.nlargest(12,'weak_q_ceiling')[['bare_case','dried_case']].itertuples(index=False,name=None)),
                    *list(subset.nsmallest(2,'weak_q_ceiling')[['bare_case','dried_case']].itertuples(index=False,name=None))]))
        bw=np.array([infer(s,flow) for s in b[:,0]]);fw=np.array([infer(s,flow) for s in f[:,0]])
        for ib,jf in chosen:
            for width,n,thermal in [(0.,1,0.),(.1,5,0.),(.1,11,0.),(.1,21,0.),(.1,11,-.02),(.1,11,.02)]:
                sb,w=samples(bw,flow,cases[ib],width,n,thermal);sf,_=samples(fw,flow,cases[jf],width,n,thermal)
                q=solve(b,f,sb,sf,w,.0013)
                q0=solve(b,f,sb,sf,w,0.) if q is not None else None
                rows.append(dict(flow=flow,bare_case=ib,dried_case=jf,sample_flow_fraction=width,streamlines=n,
                    effective_threshold_slope_per_K=thermal,min_q_outer=q,min_q_zero_pristine=q0,
                    strong_min_S_effective=sf[-1].min(),strong_max_S_effective=sf[-1].max()))
    save_csv(out/'traverse.csv',rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);run(ap.parse_args().output)

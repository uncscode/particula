"""Reverse-mode AD for the histogram and count fit; cohorts come from the forward bank."""
import os
from pathlib import Path

import numpy as np
import warp as wp

wp.config.kernel_cache_dir=os.environ.get('WARP_CACHE_PATH','/tmp/braun-inverse-warp-cache')
wp.config.quiet=True

@wp.kernel
def weights(features:wp.array2d(dtype=wp.float64),theta:wp.array(dtype=wp.float64),
            out:wp.array(dtype=wp.float64),k:int):
    i=wp.tid()
    # This expression has four history coordinates; compile an unrolled
    # reverse pass so no dynamically mutated loop accumulator is taped.
    a=(features[i,0]*theta[0]+features[i,1]*theta[1]
       +features[i,2]*theta[2]+features[i,3]*theta[3])
    out[i]=wp.exp(a)

@wp.kernel
def accumulate(w:wp.array(dtype=wp.float64),ops:wp.array2d(dtype=wp.float64),
               sums:wp.array(dtype=wp.float64)):
    i,j=wp.tid()
    wp.atomic_add(sums,j,w[i]*ops[i,j])

@wp.kernel
def score(sums:wp.array(dtype=wp.float64),theta:wp.array(dtype=wp.float64),
          obs:wp.array(dtype=wp.float64),index:wp.float64,k:int,
          bins:int,loss:wp.array(dtype=wp.float64)):
    i=wp.tid()
    denominator=sums[bins]  # weighted number in 10^15, before source normalization
    eps=wp.float64(1.e-8)
    if i<bins:
        p=sums[i]/(denominator+wp.float64(1.e-15))
        delta=wp.sqrt(p+eps)-wp.sqrt(obs[i]+eps)
        wp.atomic_add(loss,0,wp.float64(50.)*delta*delta)
    else:
        detected=denominator/sums[bins+1]
        ratio=(detected*wp.exp(theta[k])/index+wp.float64(.01))/wp.float64(1.01)
        residual=wp.log(ratio)/wp.log(wp.float64(1.25))
        wp.atomic_add(loss,0,residual*residual)

class Objective:
    def __init__(self,features,operators,obs_fraction,obs_index,device='cpu'):
        self.device=device
        self.rows,self.k=features.shape;self.bins=len(obs_fraction)
        if self.k!=4: raise ValueError("Four parcel-history coordinates required")
        self.features=wp.array(features,dtype=wp.float64,device=device)
        n=operators[:,:self.bins]
        cols=np.column_stack([n,n.sum(1),np.ones(len(n))])
        self.ops=wp.array(cols,dtype=wp.float64,device=device)
        self.obs=wp.array(obs_fraction,dtype=wp.float64,device=device)
        self.index=float(obs_index/1e15)
        def zero(shape):
            return wp.zeros(shape,dtype=wp.float64,device=device,requires_grad=True)
        self.params=zero(self.k+1)
        self.w=zero(self.rows)
        self.sums=zero(self.bins+2)
        self.loss=zero(1)

    def __call__(self,theta):
        self.params.assign(np.asarray(theta,dtype=float))
        self.sums.zero_();self.loss.zero_()
        for arr in [self.params,self.w,self.sums,self.loss]:
            arr.grad.zero_()
        with wp.Tape() as tape:
            wp.launch(weights,dim=self.rows,inputs=[self.features,self.params,self.w,self.k],device=self.device)
            wp.launch(accumulate,dim=(self.rows,self.bins+2),inputs=[self.w,self.ops,self.sums],device=self.device)
            wp.launch(score,dim=self.bins+1,inputs=[self.sums,self.params,self.obs,
                            self.index,self.k,self.bins,self.loss],device=self.device)
        tape.backward(self.loss)
        return float(self.loss.numpy()[0]), self.params.grad.numpy().copy()

def verify():
    rng=np.random.default_rng(6944)
    n=rng.random((24,25)); x=rng.normal(size=(24,4)); p=rng.random(20);p/=p.sum()
    model=Objective(x,n,p,1.1e15)
    theta=np.array([.2,-.3,.7,.2,.1])
    score,grad=model(theta)
    delta=1e-5
    fd=np.asarray([(model(theta+e*delta)[0]-model(theta-e*delta)[0])/(2*delta) for e in np.eye(5)])
    np.testing.assert_allclose(grad,fd,rtol=1e-5,atol=1e-5)
    print('Independent AD fixture',score,grad,fd)
if __name__=='__main__':
    verify()

"""Integrate uncertainty shared across paired contrasts by an independent calibration fit."""
import torch
import numpy as np
def calibrated_mu(contrasts, v, exposure_gap, slope_sd, seed=2028, draws=4000):
    """Rows are experiments, columns are specimen contrasts after plug-in adjustment.
    Covariance diag(tau^2 + sigma^2 v) + slope_sd^2 gap gap'.  Normal slope error,
    independent calibration data. Returns marginal medians and central intervals.
    """
    def tensor(z):
        return torch.as_tensor(z,dtype=torch.float64)
    gen=torch.Generator().manual_seed(seed)
    ts=torch.linspace(.0001,1.8,96,dtype=torch.float64)
    ss=torch.linspace(.0001,2.2,96,dtype=torch.float64)
    t,s=[a.flatten() for a in torch.meshgrid(ts,ss,indexing='ij')]
    D=t[:,None]**2+s[:,None]**2*tensor(v)[None,:]
    ww=(1/D).T
    base=-.5*(D.log().sum(1)+(t/.5)**2+s**2)
    out=[]
    for start in range(0,len(contrasts),64):
        ix=slice(start,start+64)
        d=tensor(contrasts[ix])
        u=tensor(exposure_gap[ix])*tensor(slope_sd[ix]).reshape(-1,1)
        z=1+u.square()@ww
        a=u@ww
        b=(d*u)@ww
        prec=1+ww.sum(0)-a.square()/z
        mean=(d@ww-a*b/z)/prec
        logw=base-.5*(z.log()+prec.log()+d.square()@ww-b.square()/z-mean.square()*prec)
        idx=torch.multinomial(logw.softmax(1),draws,True,generator=gen)
        val=mean.gather(1,idx)+torch.randn(idx.shape,generator=gen,dtype=torch.float64)/prec.gather(1,idx).sqrt()
        out.append(np.quantile(val.numpy(),[.5,.025,.975],axis=1))
    return np.concatenate(out,axis=1)

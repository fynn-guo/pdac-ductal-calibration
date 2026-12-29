"""No participant data. Demo of all three layers and out-of-domain prediction."""
from hbmsc.cli import main
from hbmsc import DeconfSurv,fit_layer3_jzs_attribution
from hbmsc.uncertainty import calibrated_mu
import numpy as np
main(['demo'])
rng=np.random.default_rng(15)
a,b,c=rng.normal(size=(3,200))
print('Synthetic bulk',fit_layer3_jzs_attribution(.6*a+.7*c,b,a))
x=rng.normal(size=(200,4))
z=rng.normal(size=(200,2))
t=np.round(rng.exponential(np.exp(-x[:,0])),2)+.01
m=DeconfSurv().fit(x[:160],z[:160],t[:160],np.ones(160),np.repeat(np.arange(4),40))
print('Synthetic test predictions',m.predict(x[160:],z[160:])[:3])
print('Synthetic adjusted intervals',calibrated_mu(rng.normal(size=(2,12)),np.ones(12),np.ones((2,12)),np.array([.02,.20])))

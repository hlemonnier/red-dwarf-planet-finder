import sys
sys.path.append('/home/user/red-dwarf-planet-finder/src')
import numpy as np, net, classic, fold2
assert net.DUR==[int(x) for x in fold2.DUR]
def clean(A,B,F0):
    ok=np.isfinite(F0).astype(np.float32); c=np.concatenate([np.zeros((len(F0),1),np.float32),ok.cumsum(1)],1); n=F0.shape[1]; i=np.arange(n)
    A=A.copy(); B=B.copy()
    for d,w in enumerate(fold2.DUR):
        k=(c[:,np.minimum(i+w-w//2,n)]-c[:,np.maximum(i-w//2,0)])<0.4*w
        A[:,d][k]=0; B[:,d][k]=0
    return np.nan_to_num(A).astype(np.float32), np.nan_to_num(B).astype(np.float32)
def mass(R,teff,logg):
    if teff<3950: return float(np.clip(R,.09,.65))  # rule of the red-dwarf search
    m=np.interp(teff,[3900,4400,5000,5500,5772,6000,6500,7000,7600],[.6,.7,.82,.95,1.,1.1,1.3,1.5,1.75])
    if np.isfinite(logg):
        q=10**(logg-4.438)*R*R
        if .4<q<2.5: m=q
    return float(m)

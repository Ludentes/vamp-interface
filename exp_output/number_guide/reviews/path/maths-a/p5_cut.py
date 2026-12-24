"""Carved cells after the 3x3 step with a rounding-safe threshold."""
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
z=np.load("exp_output/number_guide/mix/mix.npz"); V,Bd=z["V"].astype(float),z["B"].astype(float); f=np.arange(513)*46.875; L=(f>=250)&(f<=8000)
Mv=np.sqrt(maximum_filter(uniform_filter(V**2,size=(9,1)),size=(1,19))); g0=np.where(L[:,None],np.minimum(1,Mv*10**-.5/(Bd+1e-12)),1); g=np.minimum(g0,uniform_filter(g0,size=(3,3))); W=slice(round(3.98*187.5),round(5.29*187.5))
for t in(.9999,.99,.891,.5): print("gain <",t,"formula",round((g0[L][:,W]<t).mean(),3),"real",round((g[L][:,W]<t).mean(),3))

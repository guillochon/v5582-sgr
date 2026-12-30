"""HI-1B zero point against star colour, from single Gaia stars in the strip of V5582 Sgr"""
import sys,numpy as np,urllib.request,urllib.parse,io,pandas as pd,os
from novae import sky,days
import astropy.units as u; from astropy.coordinates import SkyCoord
b=np.load("../stereo-vulcanoids/data/bright_band.npz"); g=pd.DataFrame({k:b[k] for k in b.files}).rename(columns={"bp_rp":"c"}).dropna(); e=SkyCoord(g.ra.values*u.deg,g.de.values*u.deg).barycentricmeanecliptic
g["lo"],g["la"]=e.lon.deg,e.lat.deg; g=g[(abs(g.lo-266)<9)&(abs(g.la)<6)].reset_index(drop=True); g["g"]=g.V; print(len(g))
X=[]
def strip(k):
    X=[]
    ix=sky.index("B"); sel=sky.strip_days(ix,k); F,S=sky.cube(ix,sel,k); T=sky.turns(ix)((k+.5)*4)[sel]; R=np.nanmedian(sky.passes(F,S,T)[1],0)
    x=g.lo/.02-k*200+8; y=(g.la-days.LAT[0])/.02; s=(x>8)&(x<208)&(y>6)&(y<days.NLAT-7)&(g.V<9.5)&(g.V>6)
    for n in np.flatnonzero(s):
        a,b=x.values[n],y.values[n]; d=np.hypot((g.lo-g.lo.values[n])/.02,(g.la-g.la.values[n])/.02); o=(d<5)&(d>0)
        if (10**(-.4*g.g[o])).sum()>.03*10**(-.4*g.g.values[n]): continue
        i,j=int(round(a)),int(round(b)); q=R[i-3:i+4,j-3:j+4]; u_=np.arange(-3,4); 
        if not np.isfinite(q).all(): continue
        p=np.exp(-.5*((u_[:,None]-(a-i))**2+(u_[None]-(b-j))**2)/1.06**2); A=np.stack([p.ravel(),np.ones(49),np.repeat(u_,7),np.tile(u_,7)],1); m=np.linalg.lstsq(A,q.ravel(),rcond=None)[0][0]
        if m>0: X.append((g.c.values[n],g.V.values[n],g.V.values[n]+2.5*np.log10(m)))
    return X
from concurrent.futures import ProcessPoolExecutor as P
if __name__=="__main__":
    with P(2) as ex: X=sum(ex.map(strip,(65,66,67)),[])
    X=np.array(X); print(len(X)); 
    for a,b in ((-.2,.2),(.2,.5),(.5,.8),(.8,1.1),(1.1,1.4),(1.4,1.8),(1.8,2.3),(2.3,3),(3,5)):
        s=(X[:,0]>=a)&(X[:,0]<b); print("BP-RP %.1f..%.1f n %3d zp %.2f scatter %.2f"%(a,b,s.sum(),np.median(X[s,2]),1.48*np.median(abs(X[s,2]-np.median(X[s,2])))) if s.any() else (a,b))
    s=(X[:,0]<2)&(abs(X[:,2]-np.median(X[:,2]))<1); p=np.polyfit(X[s,0],X[s,2],1); print("fit c<2: slope %.3f zp(0) %.3f"%tuple(p),"all median",np.median(X[:,2]))

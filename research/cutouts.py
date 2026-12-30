"""Cutouts and control measurements for V5582 Sgr in STEREO-B. Run from the folder that holds novae/ (needs the daily maps there): python research/cutouts.py -> research/data/cutouts.npz"""
import os,sys,warnings,numpy as np; warnings.simplefilter("ignore"); sys.path.insert(0,os.getcwd())
from novae import sky,days,catalogues; from novae.lightcurve import measure
n=catalogues.novae(); n=n[n["name"]=="V5582 Sgr"].iloc[0]; ix=sky.index("B"); k=int(n.lon//4); sel=sky.strip_days(ix,k); F,S=sky.cube(ix,sel,k); t=np.array([ix[i][4] for i in sel]); tid=sky.turns(ix)((k+.5)*4)[sel]
F=F/sky.gains(F,np.nanmedian(sky.passes(F,S,tid)[1],0)); el=np.array([abs((n.lon-ix[i][6]+180)%360-180) for i in sel]); ids=np.unique(tid); E=np.arange(4,17); G=np.full((len(ids),len(E),*F.shape[1:]),np.nan,np.float32); T=np.full(G.shape[:2],np.nan)
for i in range(len(F)):
    a,e=np.searchsorted(ids,tid[i]),int(round(el[i]))-4
    if 0<=e<len(E): G[a,e],T[a,e]=F[i],t[i]
x,y=n.lon/days.STEP-k*sky.W+sky.PAD,(n.lat-days.LAT[0])/days.STEP; M=measure(G,x,y); p=np.nanargmin(np.nanmin(abs(T-n.jd),1))
r=np.random.default_rng(1); P=[(a,b) for a,b in r.uniform(-30,30,(60,2)) if np.hypot(a,b)>7 and 4<x+a<F.shape[1]-5 and 4<y+b<days.NLAT-5][:40]; Q=np.array([measure(G,x+a,y+b) for a,b in P])
i,j=int(round(x)),int(round(y)); h=12; C=G[:,:,i-h:i+h+1,j-h:j+h+1]; g=np.arange(1,8)   # elongations 5-11 deg
o=[q for q in range(len(ids)) if q!=p]; ref=np.nanmedian(C[o],0); np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),"data","cutouts.npz"),on=np.nanmean(C[p,g],0),ref=np.nanmean(ref[g],0),exc=np.nanmean((C[p]-ref)[g],0),M=M,Q=Q,p=p,T=T,E=E,off=(x-i,y-j),lon=n.lon,lat=n.lat); print(M.round(0),Q.shape,p,(x-i,y-j))

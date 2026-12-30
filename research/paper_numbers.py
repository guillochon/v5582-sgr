"""Every number in the paper that is not quoted from another paper. Run: python research/paper_numbers.py (from the paper repository root)"""
import numpy as np,pandas as pd; from pathlib import Path; D=Path(__file__).parent/"data"
d=pd.read_csv(D/"stereo_b.csv"); f,e=d.flux.values,d.error.values; t=d.jd.values-2454870; Z=20.56
z=np.load(D/"cutouts.npz"); M,Q,p=z["M"],z["Q"],int(z["p"]); w=1/e**2; k=np.array([int(x)-4 for x in d.elongation]); comb=lambda m:np.nansum(m[k]*w)/np.nansum(np.where(np.isfinite(m[k]),w,0))
print("weighted mean excess: 2009",round(comb(M[p])),"other passes",[round(comb(m)) for i,m in enumerate(M) if i!=p]); q=np.array([comb(m[p]) for m in Q]); print("40 places, same pass: sd",q.std().round(),"max",q.max().round(),"min",q.min().round()); q=np.array([comb(m[a]) for m in Q for a in range(len(M))]); print("places x passes",len(q),"sd",q.std().round(),"max",q.max().round()); print("day S/N",(f/e).round(1))
from scipy.optimize import curve_fit
g=lambda t,m,s:10**(-.4*(m+s*t-Z)); P,Cv=curve_fit(g,t,f,(11.3,.1),e,absolute_sigma=True); c=(((f-g(t,*P))/e)**2).sum(); print("fit m0 %.2f+-%.2f slope %.3f+-%.3f mag/d chi2 %.1f/%d"%(P[0],Cv[0,0]**.5,P[1],Cv[1,1]**.5,c,len(t)-2)); print("m(18 Feb) fit %.2f"%(P[0]+P[1]*11), "drop",P[1]*11,Cv[1,1]**.5*11,"t2 %.0f"%(2/P[1]))
l=np.arange(len(t)); last=t>=7; m=(f[last]*w[last]).sum()/w[last].sum(); s=w[last].sum()**-.5; print("mean 14-18 Feb m_HI %.2f +-%.2f"%(Z-2.5*np.log10(m),1.0857*s/m))
V=lambda c:-.02704+.01424*c-.2156*c**2+.01426*c**3; R=lambda c:-.02275+.3961*c-.1243*c**2-.01396*c**3+.003775*c**4; zp=lambda c:20.058+.536*c
for c in (0,.5,.94,1.5,2,2.5,3): print("BP-RP",c,"V-R %.2f  m_HI-V %.2f  m_HI-R %.2f"%(R(c)-V(c),Z-zp(c),Z-zp(c)+R(c)-V(c)))
h=f[1]; print("ASAS-HI 8 Feb %.2f +%.2f -%.2f -> BP-RP %.2f"%(12.078-d.V[1],d.V[1]-d.V_bright[1],d.V_faint[1]-d.V[1],(12.078-d.V[1]+Z-20.058)/.536))
a=pd.read_csv(D/"stereo_a.csv"); print("A: 3 sigma limits",dict(zip(a.date.str[:10],(Z-2.5*np.log10(np.maximum(a.flux,0)+3*a.error)).round(2)))); 
o=np.loadtxt(D/"ogle_V5582_Sgr.dat"); o=o[o[:,1]<90]; print("OGLE",len(o),o[0],o[-1],"last season",np.median(o[o[:,0]>6330,1])); y=np.floor((o[:,0]-5197.5)/365.25)+2010
for q in np.unique(y): s=y==q; print(int(q),s.sum(),"median I %.2f slope %.2f mag/100 d"%(np.median(o[s,1]),100*np.polyfit(o[s,0],o[s,1],1)[0]))
r=pd.read_csv(D/"rebrightening.csv"); n=r[r.feb>19]; i=n.flux.idxmax(); pk,pe=n.flux[i],n.error[i]; print("rebrightening: S/N",(n.flux/n.error).round(1).tolist()); print("peak Feb %.1f m_HI %.2f +-%.2f, rise from the mean of Feb 14-18 %.2f +-%.2f mag, factor %.1f"%(n.feb[i],Z-2.5*np.log10(pk),1.0857*pe/pk,2.5*np.log10(pk/m),1.0857*np.hypot(pe/pk,(1/w[last].sum()**.5)/m),pk/m))
at=lambda x:Z-2.5*np.log10(np.interp(x,n.feb,n.flux)); print("m_HI at the times of the ground-based magnitudes:",[(x,q,round(at(x),2),round(q-at(x),2)) for x,q in ((20.855,10.9),(23.955,11.5),(25.847,10.4),(26.363,12.02))])
nb=lambda v:-2.5*np.log10(10**(-.4*v)-10**(-.4*13.863)); print("ASAS-3 less the V=13.86 seen there in 2007: Feb 8 %.2f, m_HI-V %.2f, BP-RP %.1f; Feb 26 %.2f, m_HI-V %.2f"%(nb(12.078),d.V[1]-nb(12.078),.94+(nb(12.078)-d.V[1])/.536,nb(12.02),at(26.363)-nb(12.02)))
q=pd.read_csv(D/"rebrightening_controls.csv"); k_=q.filter(like="fake").values; print("fake stars",k_.size,"recovered/mean %.3f-%.3f"%(k_.min()/k_.mean(),k_.max()/k_.mean()),"steady stars",q.steady_stars.max(),"median change",q.steady_median.tolist(),"largest",q.steady_max.max())

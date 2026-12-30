"""Light curve of V5582 Sgr: STEREO-B, ground-based reports, OGLE. Inputs: research/data (small tables)."""
import numpy as np,pandas as pd,matplotlib.pyplot as plt,style
from pathlib import Path
D=Path(__file__).resolve().parents[2]/"research"/"data"; style.apply(); P=style.PALETTE; J0=2454832.5   # 2009 Jan 1.0 = day 1
b=pd.read_csv(D/"stereo_b.csv"); c=pd.read_csv(D/"rebrightening.csv"); c=c[c.feb>19].rename(columns=dict(m_bright="V_bright",m_faint="V_faint")); b=pd.concat([b,c[["jd","flux","error","V_bright","V_faint"]]],ignore_index=True); a=pd.read_csv(D/"stereo_a.csv"); g=pd.read_csv(D/"ground.csv"); Z=20.56
jd=lambda s:(pd.Timestamp(s[:7]+"-01").to_julian_date()+float(s[8:])-1); g["jd"]=g.date.map(jd); o=np.loadtxt(D/"ogle_V5582_Sgr.dat"); o=o[o[:,1]<90]
fig,(x,y)=plt.subplots(1,2,figsize=(style.PAGE,2.3),gridspec_kw=dict(width_ratios=(1.55,1),wspace=.2)); d=lambda j:j-J0+1-31
m=Z-2.5*np.log10(b.flux); e=np.array([m-b.V_bright,b.V_faint-m]); k=(b.flux>2*b.error).values
x.errorbar(d(b.jd)[k],m[k],yerr=e[:,k],fmt="o",ms=3.6,color=P[0],lw=.8,label=r"STEREO-B, $m_{\rm HI}$",zorder=4); x.errorbar(d(b.jd)[~k],m[~k],yerr=e[:,~k],fmt="o",ms=3.6,color=P[0],mfc="w",lw=.8,zorder=4)
x.plot(d(g.jd[g.source=="Vd"]),g.mag[g.source=="Vd"],"*",color=P[3],mfc="w",ms=7,mew=.8,zorder=5)
S=(("V","*",P[3],"ASAS-3, $V$",7),("NK","s",P[1],"Nishiyama & Kabashima, unfiltered",3.4),("SG","D",P[2],"Sun & Gao, digital camera",3.2),("R","^",P[4],"Sostero et al., $R$",4.2))
for n,q,c,l,ms in S: s=g.source==n; x.plot(d(g.jd[s]),g.mag[s],q,color=c,ms=ms,label=l,zorder=3)
t=np.array([7,18.5]); x.plot(t,11.29+.124*(t-7.5),color=style.INK,lw=.8,ls="--",zorder=2); x.axvline(23.955,color=style.MUTED,lw=.7,ls=":"); x.text(24.3,13.75,"discovery images",color=style.MUTED,fontsize=6.5,ha="left",va="center")
x.set(xlim=(4,60),ylim=(14,9.0),xlabel="Day of 2009 February (UT; day 29 = March 1)",ylabel="Magnitude"); x.legend(loc="upper right",ncol=2,**{**style.LEGEND,"fontsize":6.5},columnspacing=1.)
yr=lambda j:2000+(j-2451544.5)/365.25; w=(a.elongation>=10); u=Z-2.5*np.log10(np.maximum(a.flux,0)+3*a.error)
y.plot(yr(a.jd[w]),u[w],"v",ms=3,color=P[5]); y.text(2008.7,13.05,"STEREO-A\nlimits",fontsize=6.5,color=style.INK,ha="right",va="center")
y.plot(yr(b.jd),m,"o",ms=2.4,color=P[0]); [y.plot(yr(g.jd[g.source==n]),g.mag[g.source==n],q,color=c,ms=ms*.7) for n,q,c,l,ms in S]; y.plot(yr(o[:,0]+2450000),o[:,1],".",ms=2.2,color=style.INK); y.text(2011.5,15.3,"OGLE, $I$",fontsize=6.5)
y.axhline(19.43,color=style.MUTED,lw=.8,ls="--"); y.text(2010.8,19.25,"progenitor, $I=19.43$ (2001$-$2003)",fontsize=6.5,color=style.MUTED,ha="center",va="bottom")
y.set(xlim=(2007,2014),ylim=(20,9.5),xlabel="Year",ylabel="Magnitude"); style.save(fig,"lightcurve")

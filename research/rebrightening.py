"""V5582 Sgr on the full STEREO-B images of 2009 February 19-26, 16-24 deg from the Sun: the days after the cropped images end.
usage, from the folder that holds novae/ (needs a GPU, the daily maps and the level-0 images in cache/full): python research/rebrightening.py [map] [controls]
The six other passes are cropped at 16 deg, so the reference here is their median at 10-16 deg.  February 14-18 are measured in the same way as a check."""
import os,sys,glob,warnings,numpy as np,pandas as pd; warnings.simplefilter("ignore"); sys.path.insert(0,os.getcwd())
from novae import sky,days,catalogues,build; from novae.lightcurve import fit
D=[str(d) for d in range(20090219,20090227)]; ALT="cache/full_maps"; OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"data","rebrightening.csv")
def frames(d):
    from astropy.io import fits
    f=[f for f in sorted(glob.glob("cache/full/*.fts")) if os.path.basename(f).startswith(d)]; q=[(os.path.basename(x),fits.getdata(x).astype(np.float32)) for x in f]; q=[a for a in q if a[1].shape==(1024,1024)]
    return [a[0] for a in q],(0,1024,0,1024),np.stack([a[1] for a in q])
def maps():
    R={}
    for i,d in enumerate(D):
        near=[x for x in D if x!=d and abs(D.index(x)-i)<=(1 if 0<i<len(D)-1 else 2)]     # three days in all, also at the ends
        for x in (d,*near): R.setdefault(x,None); R[x]=R[x] or frames(x)
        for x in list(R):
            if D.index(x)<i-2: R.pop(x)
        s=days.solutions("B",d); m=build.day_map(R[d],s,[R[x] for x in near],(12.,24.5)); days.save(days.path("B",d,ALT),m[0],m[1],dict(m[2],sig="")); print(d,len(R[d][0]),"frames,",m[2]["nf"],"used",flush=True)
OFF=[(-.35,.25),(.3,.35),(-.3,-.4),(.4,-.25),(.12,-.5),(-.15,.55)]; ADD=[2500,2500,5500,5500,5500,2500]     # fake stars: offsets (deg) and fluxes
def controls():
    """six fake stars added to the raw images of each day, and the steady stars as bright as the nova -> data/rebrightening_controls.csv"""
    global frames,ALT
    from vulcanoids import geom,images; from vulcanoids.frames import xy
    n=catalogues.novae(); n=n[n["name"]=="V5582 Sgr"].iloc[0]; o=np.array(OFF); l,b=np.radians(n.lon+o[:,0]),np.radians(n.lat+o[:,1]); v=np.stack([np.cos(b)*np.cos(l),np.cos(b)*np.sin(l),np.sin(b)],-1); real,main_=frames,ALT
    def fake(d):
        nm,box,Q=real(d); s=days.solutions("B",d)
        for i,k in enumerate(nm):
            if k in s: q=v@geom.basis(s[k]["S"],s[k]["side"]).T; p=xy(s[k]["coef"],q[:,0]/q[:,2],q[:,1]/q[:,2]); images.add_sources(Q[i],p[:,0],p[:,1],np.array(ADD)*float(s[k]["exp"])/1200)
        return nm,box,Q
    frames,ALT=fake,"cache/full_fakes"; maps(); frames,ALT=real,main_; W=400; c0=int(n.lon/days.STEP)-W//2; M=[]; rows=[]
    def grid(f): m=days.load(f); a=np.full((W,days.NLAT),np.nan,np.float32); q=c0-m["col0"]; x0,x1=max(q,0),min(q+W,len(m["F"])); a[x0-q:x1-q]=m["F"][x0:x1]; return a
    A=np.array([grid(days.path("B",str(d))) for d in range(20090214,20090219)]+[grid(days.path("B",d,ALT)) for d in D]); C=[grid(days.path("B",d,"cache/full_fakes")) for d in D]; ref=np.nanmedian(A,0); mx=lambda k:ref>=sky.maximum_filter(np.nan_to_num(ref),k)
    st=(ref>4000)&(ref<3e5)&mx(3); B=A/np.array([np.nanmedian((a/ref)[st]) for a in A])[:,None,None]; y0=(n.lat-days.LAT[0])/days.STEP; X,Y=np.nonzero((ref>2000)&(ref<7000)&mx(9)); k=(np.hypot(X-W//2,Y-y0)>6)&(abs(Y-y0)<75)&(X>5)&(X<W-6); d=B[:,X[k],Y[k]]-np.nanmedian(B[:5,X[k],Y[k]],0)
    for i,day in enumerate(D):
        r=[]
        for (a,b),f in zip(OFF,ADD): x,y=(n.lon+a)/days.STEP-c0,(n.lat+b-days.LAT[0])/days.STEP; p,q=round(x),round(y); r.append(fit((C[i]-A[i+5])[None,p-3:p+4,q-3:q+4],x-p,y-q)[0]/f)
        e=d[i+5]; e=e[np.isfinite(e)]; rows.append(dict(day=day,**{f"fake{j+1}":x for j,x in enumerate(r)},steady_stars=len(e),steady_median=np.median(e),steady_scatter=1.4826*np.median(abs(e-np.median(e))),steady_max=e.max()))
    o=pd.DataFrame(rows).round(3); print(o.to_string(index=False)); o.to_csv(OUT.replace(".csv","_controls.csv"),index=False); q=o.filter(like="fake").values; print("recovered fraction / mean: %.3f to %.3f"%(q.min()/q.mean(),q.max()/q.mean()))
def main():
    n=catalogues.novae(); n=n[n["name"]=="V5582 Sgr"].iloc[0]; ix=sky.index("B"); k=int(n.lon//4); sel=sky.strip_days(ix,k); F,S=sky.cube(ix,sel,k); tid=sky.turns(ix)((k+.5)*4)[sel]; t=np.array([ix[i][4] for i in sel]); el=np.array([abs((n.lon-ix[i][6]+180)%360-180) for i in sel])
    F=F/sky.gains(F,np.nanmedian(sky.passes(F,S,tid)[1],0)); near=tid==tid[np.argmin(abs(t-n.jd))]; other=[np.nanmedian(F[(tid==p)&(el>=9.5)&(el<16.6)],0) for p in np.unique(tid[~near])]; ref=np.nanmedian(other,0)
    x,y=n.lon/days.STEP-k*sky.W+sky.PAD,(n.lat-days.LAT[0])/days.STEP; r=np.random.default_rng(1); P=[(a,b) for a,b in r.uniform(-30,30,(60,2)) if np.hypot(a,b)>7 and 4<x+a<F.shape[1]-5 and 4<y+b<days.NLAT-5][:40]
    def at(m,a,b): i,j=int(round(a)),int(round(b)); return fit((m-ref)[None,i-3:i+4,j-3:j+4],a-i,b-j)[0]
    def star(R): from_=(R>4000)&(R<3e5)&(R>=sky.maximum_filter(np.nan_to_num(R),3)); X,Y=np.ogrid[:R.shape[0],:R.shape[1]]; return from_&(np.hypot(X-x,Y-y)>5)&(abs(Y-y)<120)
    st=star(ref); rows=[]; J=[(t[i],el[i],F[i]) for i in np.flatnonzero(near&(el>12.5)&(el<16.3))]
    for f in sorted(glob.glob(f"{ALT}/B/*.npz")):
        m=days.load(f); o=(k*sky.W-sky.PAD-m["col0"]+9000)%days.NLON-9000; G=np.full(F.shape[1:],np.nan,np.float32); a,b=max(o,0),min(o+len(G),len(m["F"])); G[a-o:b-o]=m["F"][a:b]; J.append((float(m["t"]),abs((n.lon-float(m["lonS"])+180)%360-180),G))
    V=lambda q:sky.ZP-2.5*np.log10(np.maximum(q,1.))
    for jd,e,m in J:
        q=(m/ref)[st]; q=q[np.isfinite(q)]; g=np.median(q) if len(q)>=10 else np.nan; m=m/g; f=at(m,x,y); c=np.array([at(m,x+a,y+b) for a,b in P]); c=c[np.isfinite(c)]; s=1.4826*np.median(abs(c)); s=np.hypot(s,.05*f)       # 5%: steady stars of this brightness drift by up to that (controls)
        rows.append(dict(jd=jd,feb=jd-2454862.5,elongation=e,gain=g,stars=len(q),flux=f,error=s,places=len(c),places_max=c.max() if len(c) else np.nan,m_HI=V(f),m_bright=V(f+s),m_faint=V(f-s)))
    o=pd.DataFrame(rows).round(4); print(o.round(3).to_string(index=False)); o.to_csv(OUT,index=False)
    print("same measurement on the other passes at 10-16 deg:",np.round([at(np.nanmedian(F[(tid==p)&(el>=9.5)&(el<16.6)],0),x,y) for p in np.unique(tid[~near])]))
if __name__=="__main__":
    if "map" in sys.argv: maps()
    main()
    if "controls" in sys.argv: controls()

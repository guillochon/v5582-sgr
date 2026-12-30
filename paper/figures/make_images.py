"""STEREO-B images at the place of V5582 Sgr. Input: research/data/cutouts.npz (research/cutouts.py)."""
import numpy as np,matplotlib.pyplot as plt,style
from pathlib import Path
z=np.load(Path(__file__).resolve().parents[2]/"research"/"data"/"cutouts.npz"); style.apply()
fig,ax=plt.subplots(1,3,figsize=(style.COLUMN,1.5),sharey=True,gridspec_kw=dict(wspace=.06)); h=12; e=[-(h+.5)*.02-z["off"][0]*.02,(h+.5)*.02-z["off"][0]*.02,-(h+.5)*.02-z["off"][1]*.02,(h+.5)*.02-z["off"][1]*.02]; F=[z["on"]/1e3,z["ref"]/1e3,z["exc"]/1e3]
for a,f,t,(lo,hi) in zip(ax,F,("2009 Feb 7$-$13","other orbits","difference"),((-6,14),(-6,14),(-1.5,4))):
    a.imshow(f.T,origin="lower",extent=e,vmin=lo,vmax=hi,cmap="gray_r",interpolation="nearest"); a.set_title(t,pad=3); a.plot([.06,.12],[0,0],color=style.PALETTE[1],lw=1); a.plot([0,0],[.06,.12],color=style.PALETTE[1],lw=1); a.set_xticks([-.2,0,.2]); a.minorticks_off(); a.set_xlabel(r"$\Delta\lambda$ (deg)" if a is ax[1] else "")
ax[0].set_ylabel(r"$\Delta\beta$ (deg)"); print([(f.min().round(1),f.max().round(1)) for f in F]); style.save(fig,"images")

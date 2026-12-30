"""Write paper/table.tex from research/data/stereo_b.csv and rebrightening.csv.  usage: python research/table.py"""
import numpy as np,pandas as pd; from pathlib import Path; R=Path(__file__).resolve().parents[1]; D=R/"research"/"data"; Z=20.56; V=lambda f:Z-2.5*np.log10(f)
a=pd.read_csv(D/"stereo_b.csv"); b=pd.read_csv(D/"rebrightening.csv"); b=b[b.feb+0>19]; J=2454862.5
c=[]
for t,f,e in [*zip(a.jd-J,a.flux,a.error),*zip(b.jd-J,b.flux,b.error)]: c.append(f"{t:.1f} & {f/e:.1f} & "+(f"$>{V(f+2*e):.1f}$" if f<2*e else f"${V(f):.2f}^{{+{V(f-e)-V(f):.2f}}}_{{-{V(f)-V(f+e):.2f}}}$"))
h=len(c)//2; T="\n".join(f"{x} & {y} \\\\" for x,y in zip(c[:h],c[h:]))
(R/"paper"/"table.tex").write_text(r"""% written by research/table.py
\begin{table}[t]
\centering
\caption{Daily means of V5582~Sgr from STEREO-B. $S/N$ is the excess in units of its uncertainty. The limit for February 17 is the excess plus $2\sigma$.}
\label{tab:lc}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{ccc@{\hspace{14pt}}ccc}
\toprule
Feb & $S/N$ & $m_{\rm HI}$ & Feb & $S/N$ & $m_{\rm HI}$ \\
(UT) & & (mag) & (UT) & & (mag) \\
\midrule
"""+T+r"""
\bottomrule
\end{tabular}
\end{table}
""",encoding="utf8",newline="\n"); print(T)

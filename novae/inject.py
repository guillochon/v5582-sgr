"""Hide fake new stars in the raw pixels of a sample of blocks and map those days again.   usage: python -m novae.inject <A|B> [number of blocks]
-> cache/inj/<A|B>/*.npz and cache/inj/fakes_<sc>_<first day>.npz; then `python -m novae.sky <A|B> --alt cache/inj` searches them"""
import sys, os, glob, re
from . import ROOT, VULC, build, days, fakes
OUT = os.path.join(ROOT, "cache", "inj")
def main(sc, n=16):
    old = sorted(re.search(r"_(\d{8})\.npz", f).group(1) for f in glob.glob(os.path.join(OUT, f"fakes_{sc}_*.npz"))); av = set(days.available(sc))
    B = sorted(re.search(r"_(\d{8})_ast", f).group(1) for f in glob.glob(os.path.join(VULC, "cache", f"{sc}_????????_ast.npz"))); B = [b for b in B if sum(days.shift(b, k) in av for k in range(21)) >= 15]
    pick = old if len(old) >= n else sorted(set(old) | {b for b in (B[int((i + .5)*len(B)/n)] for i in range(n)) if all(abs(int(b) - int(o)) > 100 for o in old)})
    os.makedirs(os.path.join(OUT, sc), exist_ok=True)
    for b in pick:
        d0, d1 = b, days.shift(b, 17); j = build.todo(sc, OUT, (d0, d1)); f = os.path.join(OUT, f"fakes_{sc}_{b}.npz")
        if not j: continue
        fk = fakes.Fakes(int(b), sc, d0, d1); j = [(d, days.signature(sc, d)) for d in days.available(sc) if d0 <= d <= d1]     # fakes depend on the days present: map the block afresh
        build.run(sc, j, OUT, fk, lambda *x: print(*x, flush=True)); fk.save(f)
if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)

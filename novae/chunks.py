"""Run the map step in short pieces, giving the GPU place back between them, until every day on disk at the start is done.   usage: python -m novae.chunks <A|B> [days per piece]"""
import sys, os, subprocess
from . import ROOT, VULC, build
HEAVY = [sys.executable, os.path.join(VULC, "scripts", "heavy.py")]
def main(sc, n=250):
    first = {d for d, _ in build.todo(sc)}; last = None          # days that arrive meanwhile may be mapped too, but are not waited for
    while (k := first & {d for d, _ in build.todo(sc)}) and k != last:
        print(f"{sc}: {len(k)} days to map", flush=True); last = k; r = subprocess.run(HEAVY + ["--gpu", "--free", "4", sys.executable, "-m", "novae.build", sc, "--limit", str(n)], cwd=ROOT)
        if r.returncode: return r.returncode
    if k: print(f"{sc}: {len(k)} days could not be mapped and are left out of the search; the next run tries them again: {' '.join(sorted(k)[:20])}", flush=True)
    return 0
if __name__ == "__main__": sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 250))

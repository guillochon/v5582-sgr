"""The whole search on whatever days are on disk.   usage: python -m novae.run <A|B> [...]
Resumable: finished maps, strips and fakes are kept, and only what new days change is redone.  Every heavy step takes its turn through heavy.py."""
import sys, os, subprocess
from . import ROOT, chunks, catalogues
def step(*a, gpu=False):
    r = subprocess.run(chunks.HEAVY + (["--gpu"] if gpu else []) + ["--free", "4", sys.executable, "-m", *a], cwd=ROOT).returncode
    if r: sys.exit(f"{a} failed with code {r}")
if __name__ == "__main__":
    if not (os.path.exists(catalogues.VSX) and os.path.exists(catalogues.NOVAE)): step("novae.catalogues")
    for sc in sys.argv[1:] or ["A"]:
        if chunks.main(sc): sys.exit("mapping failed")
        step("novae.sky", sc); step("novae.inject", sc, gpu=True); step("novae.sky", sc, "--alt", os.path.join("cache", "inj")); step("novae.vet", sc); step("novae.report", sc)

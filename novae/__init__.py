"""Search for new stars in STEREO HI-1 images.  Reads ../stereo-vulcanoids in place (never writes there)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VULC = os.environ.get("VULC_ROOT", os.path.join(ROOT, "..", "stereo-vulcanoids"))
sys.path.insert(0, os.path.join(VULC, "src"))

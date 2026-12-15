"""Archive entry point. The canonical verifier is versioned with the experiment code."""
from pathlib import Path
import runpy
import sys

sys.dont_write_bytecode = True
base = Path(__file__).resolve().parents[3]
runpy.run_path(str(base / "native_embodied_brain_v4/phase8a/recheck_8a.py"), run_name="__main__")

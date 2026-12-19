"""Build artifacts only after all paired episodes have closed."""

import subprocess
import sys

for script in ["analysis", "audit", "plot", "report"]:
    subprocess.run([sys.executable, "-B", script + ".py"], check=True)

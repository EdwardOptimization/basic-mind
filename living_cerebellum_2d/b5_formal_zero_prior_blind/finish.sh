#!/bin/bash
set -eu
export MPLCONFIGDIR=$PWD/.mpl
while [ "$(find raw -name '*.npz' | wc -l)" -lt 45 ]; do
    if grep -Eq 'Traceback|AssertionError|Error:' formal.log 34.log 35.log; then tail -n 15 *.log; exit 1; fi
    sleep 5
done
python3 -B analysis.py
python3 -B plot.py
python3 -B audit.py
python3 -B report.py
python3 -B -c 'from verify import inventory,Path;Path("checksums.sha256").write_text(inventory())'
python3 -B verify.py

source env.sh
while true; do
 if grep -qE 'Traceback|Error|assertion failed' results/gpu.log || [ -f results/selection.log ]; then tail -12 results/gpu.log; break; fi
 if [ -f "raw/g$1.npz" ]; then tail -1 results/evolution.csv; df -h .; break; fi
 sleep 15
done

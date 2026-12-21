source ./env.sh
ulimit -c 0
for tag in J20r1 J18r2 J20r2; do
 "$P" monitor.py raw/$tag.npz
 "$P" -c "from verify import training_audit; print(training_audit('$tag'))"
done
"$P" monitor.py results/part2_timing.csv
"$P" analyze.py
"$P" figure.py
"$P" verify.py --initial-audit

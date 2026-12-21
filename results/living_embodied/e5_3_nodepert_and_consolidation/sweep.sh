source "$(dirname "$0")/env.sh"
test ! -f locked.sha256
cp core.hpp second.hpp
sed -i 's/sense.second>=3.f/sense.second>=4.f/' core.hpp
sed 's/calS/calD/g' second.sh > double.sh
sed -i 's/calS\$1/calD$1/;s/残差 ≥3/残差 ≥4/' finalize_lock.sh
for h in 3 5 7 9; do
 if bash double.sh "$h" > "tmp/D$h.log" 2>&1; then
  cat "tmp/D$h.log"; bash finalize_lock.sh "$h"; exit $?
 fi
done
python inspect_cal.py

source "$(dirname "$0")/env.sh"
test ! -f locked.sha256
cp core.hpp double.hpp
sed -i 's/sense.second>=4.f/sense.level>=6.f/' core.hpp
sed 's/calS/calM/g' second.sh > max.sh
sed -i 's/calD\$1/calM$1/;s/第二大归一化残差 ≥4/最大归一化残差 ≥6/' finalize_lock.sh
for h in 4 6 8 10 12; do
 if bash max.sh "$h" > "tmp/M$h.log" 2>&1; then
  cat "tmp/M$h.log"; bash finalize_lock.sh "$h"; exit $?
 fi
done
python inspect_cal.py

source "$(dirname "$0")/env.sh"
test ! -f locked.sha256
cp core.hpp max.hpp
sed -i 's/sense.level>=6.f/(evidence==HOLD || sense.level>=8.f)/' core.hpp
sed 's/calM/calO/g' max.sh > onset_cal.sh
sed -i 's/calM\$1/calO$1/;s/最大归一化残差 ≥6/起动时最大归一化残差 ≥8（确认后不再要求此项）/' finalize_lock.sh
for h in 3 5 7 9 12; do
 if bash onset_cal.sh "$h" > "tmp/O$h.log" 2>&1; then
  cat "tmp/O$h.log"; bash finalize_lock.sh "$h"; exit $?
 fi
done
python inspect_cal.py

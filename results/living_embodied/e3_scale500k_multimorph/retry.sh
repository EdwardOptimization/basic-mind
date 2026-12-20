source env.sh
for it in 70 40 90 120 160; do
 [ ! -e raw/training.sha256 ] || exit 1
 mkdir "raw/refine$it"
 mv raw/{warm_crawler6.npz,crawler.bin,birth.json,baseline.json} "raw/refine$it/"
 cp results/{refine.log,check.log,baseline.log} "raw/refine$it/"
 case $it in 70) n=40;;40) n=90;;90) n=120;;120) n=160;;160) n=210;;esac
 "$T" -B refine.py "$n" > results/refine.log 2>&1
 "$P" -B check.py > results/check.log 2>&1
 "$P" -B baseline.py > results/baseline.log
 if "$P" -B -c 'import evolve; evolve.birth()'; then
    exec bash run.sh
 fi
done
exit 1

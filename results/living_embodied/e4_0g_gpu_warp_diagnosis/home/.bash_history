mount -t tmpfs -o size=512m tmpfs "$PWD/cache" && mount -t tmpfs -o size=512m tmpfs "$PWD/tmp"
source env.sh; set +e; df -h . tmp cache; "$P" -u probe.py >logs/probe 2>&1; tail -4 logs/probe
bash cpu.sh
"$P" -u openloop.py > logs/open 2>&1; tail -12 logs/open
mv kernels?.so tmp/; ln -s tmp/kernels6.so .; ln -s tmp/kernels8.so .; df -h .; "$P" -u closed.py >tmp/closed 2>&1; tail -12 tmp/closed
grep -E 'begin|done|Error|Traceback' tmp/closed | tail; df -h .
"$P" -u align.py > tmp/align 2>&1 && cp tmp/open.csv.xz results/; tail -1 tmp/align; ls -lh tmp/open*; df -h .
"$P" -u duplicate.py > tmp/duplicate 2>&1; tail -8 tmp/duplicate; df -h .
cp tmp/{cpp,orig,tol,contact,jac}{6,8}.npy results/; cp tmp/{closed,duplicate,align} logs/; sha256sum tmp/*.so; df -h .
wc -l results/duplicates.csv; tail -10 tmp/duplicate
"$P" -u ordered.py >logs/ordered 2>&1; tail -8 logs/ordered
for n in 6 8; do cp tmp/kernels$n.so kernels$n.staged && mv -Tf kernels$n.staged kernels$n.so; cp tmp/record$n.so record$n.so; done; sha256sum *.so; date -Is
exit

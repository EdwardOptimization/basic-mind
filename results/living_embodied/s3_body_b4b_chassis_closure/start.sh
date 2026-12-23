#!/bin/bash
set -euo pipefail
source env.sh
test ! -e LOCK.initial.md
"$P" gate.py
cat .cache/prereg > LOCK.initial.md
cat >> LOCK.initial.md <<'TEXT'

最终 Gate 0 以 8101–8104 在实际全批测时，含 15% 余量。每体每臂统计四世界均值同时 K>0.02、下降和跃升均正的初代个体数，要求至少一个。B 的前向相关取中位数。零策略与零力矩检查均要求全程直立。固定 500 tick 夹具含极限 ±2.5 两组循环权重的压力样本、外标量 ±1000、48 次通道置换与二倍量纲验证。静态审核、溢出、断传动力矩和下表各门均通过。

```json
TEXT
cat results/gate.json >> LOCK.initial.md
echo '```' >> LOCK.initial.md
sha256sum LOCK.initial.md PRIORS_LEDGER.md *.hpp *.cpp *.cu *.sh $(ls *.py | grep -vE '^(report|figure)\.py$') raw/* results/*.json dev/* > initial.sha256
timeout --signal=TERM 4200 "$P" -u evolve.py > results/training.log 2>&1
"$P" trajectory.py
"$P" -u selection.py > results/freeze.log 2>&1

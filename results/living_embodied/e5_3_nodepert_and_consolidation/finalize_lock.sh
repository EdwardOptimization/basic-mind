source "$(dirname "$0")/env.sh"
test ! -f locked.sha256
cmp LOCK.md LOCK.initial.md
head -8 LOCK.md > first.md
test "$(sha256sum first.md | cut -c1-64)" = "$(cut -c1-64 initial.sha256)"
bash build.sh unit
python unit.py | tee initial_unit.log
python qualify.py "calM$1" > calibration.pass
cat design.md >> LOCK.md
cat >> LOCK.md <<EOD

## 校准复核与最终共同滤波

3001..3008，四臂中心各四场。单用 4×（上限 .5）、4×（上限 1）、6×（上限 1）、2×（上限 1）均在 Crawler6 的 3001 风暴翻倒后开门，未翻倒修复分别有 4、2、2、5 次超过 200 ms。用户明确允许四臂一致用带噪姿态和连续残差确认。最终沿用原尺度分母，绝对残差 b≥err 时系数 g0，下降 min(1,4g0)。只在已有带噪竖直分量 x[3N]>0 且最大归一化残差 ≥6 且 g4×surprise+g5>0 连续 $1 拍后放行原门幅。证据计数饱和，任一条件丢失立即清零，不接触评测时钟或真实姿态。旧三对照保持原实现。共同修改没有独立随机化，不能把相对 E3 的差单归因于快降。

通过条件为各前缀零开门、写入和动作差，前缀直立者损伤期均能开门，未翻倒修复全部 ≤200 ms，断连零力矩。翻倒仍严格计失败，即使门关闭。校准结果 $(cat calibration.pass)。各尝试见 results/cal*.csv。关闭巩固与独立原核逐位测试见 initial_unit.log。初始文本与神谕预注册快照分别为 first.md 和 LOCK.initial.md。第二锁后不再改变。
EOD
bash lock.sh
bash train.sh > train.log 2>&1

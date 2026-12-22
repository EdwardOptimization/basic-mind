# R8 开环参照确认

预检后、封冠和解封前，用户明确确认「A 对原版零差，C 对仅替换 β、σ 的参照零差，另报原版差值」。与 LOCK.initial.md 共用同一标准。original_r7_max、reference_max、zero_stream_max 分列在 raw/pre.json、raw/champion.json、results/audit.json。reference.hpp 仅将 R7 原命名空间改名，reference_fixed.hpp 在此基础上替换初始 β、去掉动态更新、替换 σ。B/D 的独立参照在原版更新结束后才用当前输出补写下一拍 lag。

# V5 · Phase 9A

这里的计算只依赖连续二维源生态和电气接线台架。报告在 `docs/V5_PHASE9A_HANDOFF.md`，预登记、完整种群谱系、留出摘要和图表在 `results/homogeneous_zygote_v5/phase9a/`。此目录不包含外部考场。封存后如需复算，在原工作区根目录运行

```sh
python3 -B homogeneous_zygote_v5/phase9a/recheck_9a.py --readonly --full
```

复核不调用网络、GPU 或远程会话，只在系统临时目录编译 C++17。依赖 Python、NumPy、GCC 13、OpenMP、libclang 和原只读上游。校验失败时用输出的文件名或断言定位，不能删除开封记录或重新抽样。脚本末尾的 PASS 表示复算一致。科学结论另见 `score/graduation.json` 中的 `science_conjunction`。

## 路径和数据

|入口|负责的证据|
|---|---|
|`world2d.hpp`、`conduit.hpp`|物质形变、压力与失效、迟滞管线、两端独立带符号接线|
|`kernel.hpp`、`terminal.hpp`、`contacts.hpp`|一份细胞方程、单触点符号、实存边传播、局部交叉接点、触压校准与制动|
|`unit.cpp`、`ast_gate.py`、`sanity.cpp`、`preflight.py`|同史隔离、延迟、全秩、无域分支、物理探针及成熟开发预演|
|`match.hpp`、`batch.cu`、`evolve.py`|同一套整生物理，标量循环和每个体一个 GPU 线程，按终身正盈余做选择|
|`protocol.py`、`train_pair.py`、`pedigree.py`|排他锁、选择日程、三端共同岛、决选与冠军哈希|
|`collect.py`|连接中断后仅取回原始输出，核对远端散列、谱系与转运前后数据|
|`design.py`、`panels.py`、`trial.cpp`|选手、世界、留出任务顺序、焦点席位、逐拍摘要和同状态局部对照|
|`grades.py`、`inference.py`、`switch_audit.py`|统一检验族、整世界翻转、换线分段下界与合取|
|`stats.py`、`diagnostics.py`|冻结评分与另外列出的描述性费用、暴露及通路分解|
|`echo_bench.cpp`、`echo.py`|独立的无营养奖励接线诊断，仅作解释，不参与选择与合取|

`worlds.i64` 按 `design.bins` 插入顺序、小端 64 位整数保存。字段由 `panels.enum` 从 C++ 枚举解析。用 `design.load` 还原为具名字段，`design.group` 将同臂补样按世界号连接。对照和完整体的样本量不全相同，配对差只能用共同的前缀。下例只读原始档案。

```python
from protocol import OUT, BASE, authorized
from design import bins, load, group
d = authorized()
data = load((OUT / "worlds.i64").read_bytes(), bins(d, BASE))
p = group(data, "pvp")
print(len(p), p["R"].mean(), p["hard"].sum())
```

`switch.csv` 是非致死电气台架，`epoch` 从 0 编号，`plastic_off` 标记冻结，`cue_inverted` 是同史反号的影子输出投影，并未执行。`echo.csv` 用模拟牵张回传单独测局部接点，`plastic` 为 0 表示全程冻结、1 表示全程可塑、2 表示第一段可塑且换线时才冻结。窗口 0 是最初 16 拍，窗口 1 为后 128 拍。两项实验的输入、可用信息与计分口径不同。

## 能复算到哪里

离线完整复核从创始种子和每代账本还原所有选择结果，核验重叠岛的完整设备间记录及 CPU 重放哈希，抽取 1,824 生现场重算，重新生成全部 4,096 份探针私池，重新执行 16 线程全留出、非致死电气台架、接点诊断、逐字节比对、能量守恒与统计。开发微岛、双卡完整人口以及编译器消毒测试通过原始账本和独立核验保护，不会在离线复核时整批重训。另有可选的开发切片 UBSan 重放

```sh
python3 -B homogeneous_zygote_v5/phase9a/extra_validation.py --readonly
```

`selection/raw_3.npz` 与 `selection/raw_4.npz` 是云端原始文件。`selection/cloud/` 保持相同数组并增加种群散列。首次 Colab 输出连接失败，相关命令、错误和恢复记录也保留在 `logs/`。无需接入 Colab 来复核。

### 决选入口说明

冻结的 `pedigree.py` 在独立脚本入口缺少对 `sys` 的导入。本轮从 Python 导入已锁定的函数，执行的决选调用为下式。路径参数是与训练输入相同的本机编译库。独立脚本的入口没有用于此次决选。复核入口只调用只读的验证函数，不需要这个库。

~~~python
import sys, pedigree
pedigree.cross(sys.argv[1])
~~~

决选会排他写入原始证据。已封存的工作区只应使用复核入口。

光谱差异的开封后描述性分析由 spectral_accounting.py 对原始摘要计算。它保留了双方盈利、只有一方盈利和双方都为零的分组，以及每 96 拍的事件差异。它不向检验族增加比较，不改变必经项、样本量或主判定。

# Meta-Genome v2 离线观察器

这份包只作离线重放与接口核对。没有执行器接口。不能把五个探索动作或 0 号低成本动作解释成力、力矩、关节位置或真实安全机制。正式判定另见项目 `docs/META_GENOME_V2_HANDOFF.md`。包中只有开发样例。

## 运行

需要小端 Linux、Python 3.10 以上和支持 C++17 的 g++。不依赖 GPU、网络、NumPy 或训练程序。解压后执行 `python -B mg2_shadow.py`，会验证内部清单，在空目录编译，重放 16 份基因各 6 条开发样例并检查动作不符、零反馈、延迟、死亡和重置。独立标量身体用展开的数组复写计算，运行时与 964 B 紧凑身体并行核对。双份见证开销不属于单个个体。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from mg2_shadow import Shadow, build, verify

verify()
with TemporaryDirectory() as tmp:
    with Shadow(build(tmp), Path("v2_seed0.bin").read_bytes()) as s:
        out = s.sample([0x380a30, 0x380830, 0x380a30], 3001)
        if not out["dead"]:
            # Synthetic round trip only. A passive log reader must supply the actual command.
            ack = s.finish(out["expect"], 0)
            print(out, ack)
```

每个独立生命使用新对象或 `reset()`。串行处理，最多 65,535 拍。一次 `sample(triple,tie)` 读三份同拍 24 位触感及不依赖环境答案的 32 位平局数。位 0–11 与 12–23 进入两库。每次先收存活和活跃费，随后可选择付费预演，再收运动费。任一支出后余额耗尽即停，此时 `dead` 为非零，`expect=-1`，不能执行或结算动作。其余情况只可调用一次 `finish(actual,value)`。实际动作必须等于 `expect`，不符时抛出异常，拒绝记账，此时可提交正确记录或终止该条重放并重置。切勿用建议动作覆盖实际动作。不同轨迹上的后果不能当成已知反事实。

- `value=None` 表示等待下一次接触后合并结算，第二动作末必须交回整数。`value=0` 为已送达的零反馈。单次实际反馈范围为 −192 到 40。死亡码 1、2、3、4 分别表示基本开支、预演、肉身动作、损伤致死。死亡后不能继续采样。
- `greedy` 为含探索加分的首选，`second` 为次选。`flags` 低位表示已付费预演，次低位表示否决。`chosen` 是计划动作。`confidence` 为 0 时没有可靠的后继地址，不能把这时的否决解释为预测到未来。`danger` 和 `meal` 来自所预测地址的局部痕迹，`scar` 来自本触面。`gate`、`refusal` 为整数门值。`new`、`evicted`、`woke`、`switched`、`parallel` 在触面读出时发生。`slept`、`folded` 在结算时发生。
- 身体初始为 32,768 刻度，每单位能量 64 刻度。按拍扣 40，再扣每个父槽 1 及活跃子槽 2，预演扣 6，低成本动作扣 24，其他动作扣 80。回执给出实际余额、堆占用和活跃数。死亡账单允许负值。积分没有额外的预测奖励。

## 基因

`v2_all.bin` 按 D120 初始化 0 到 15 依次存放每个宽域末代首名的 304 B，`v2_seed0.bin` 固定为第 0 份，不按分数选。程序为有符号 int8，前 64 B 为 4×16 共享隐层，接着 12 个 20 B 头，各含 16 路直连和 4 个隐单元读出。顺序为试探、风险、共享、父估值、正负步长、预演、否决、休眠、唤醒、换出和新生。字节中没有个体经历。离散纹理、大额食物、损伤量和动作空间都需要独立适配与闭环验证，不能直接用这个观察器判定真实机器人的表现。

# Meta-Genome v3 离线观察器

仅在离线影子模式使用。没有连接任何模拟器、机械执行器、云端推断或优化器。固定主组 16 份入选程序以创始编号排序，`v3_all.bin` 顺序连接 16 × 284 B signed int8，单份 `v3_seed0.bin` 为预定 0 号。每份身体 964 B，观察器另有一份展开的独立整数见证，与紧凑状态逐字节核对，不属于个体记忆。

需要小端机器、支持 C++17 的 g++ 和 Python 3.10+ 标准库。解压后执行 `python -I -B mg3_shadow.py` 会校验文件哈希，在临时目录编译，并复查 16 份基因对应的 128 条两拍开发历史和错误输入。未随包带入终验样本。

```python
import tempfile
import mg3_shadow as shadow

shadow.verify()
with tempfile.TemporaryDirectory() as path:
    lib = shadow.build(path)
    with shadow.Observer(lib, shadow.gene(0)) as body:
        # 每个三元组是同一时刻同一触面的三次 24 位读数。
        for contact, tie, value in [([211, 211, 211], 7, None), ([7, 7, 7], 10, 0)]:
            proposal = body.sample(contact, tie)
            if proposal["death"]:
                break
            # 此处仅为合成的无食物演示，假设日志的动作与提案一致。
            receipt = body.finish(proposal["require"], value)
            if receipt["death"]:
                break
        state = body.snapshot()
```

- `sample(raw, tie)` 先收生命和维护费，按实际分配收建设费，知道后继且过门才可付费读取，最后计运动。平局数为与环境后果独立的 uint32。`require` 是运动成功后的动作编号 0–5，−1 表示当拍未出手。`lead` 是预演前首选。`flags` 的最低位是完成查询，下一位是改选。`queries` 是已扣费候选数，可能在扣款时死亡。`destination` 和 `destination2` 为个体地址，各自只有正置信度时有效，`delta` 是加到候选的分数刻度，和外部能量分开记录。
- 第一个动作后用 `finish(实际动作, None)` 表明尚无结算。第二个动作后必须给整数实得结果 [−192,72]，其中 0 是实际结算。两个动作之一为 0 时不接受正食物。只能提交执行过且与提案相同的动作。分歧时结束该段记录，禁止假定他人后果属于本身体。一次生命最多 65,535 次接触，`reset()` 才能开始新生命。死亡码依次对应先付维护、建设、预演、运动、伤害。
- 只读快照 `snapshot()` 输出 964 B，不含未来信息、隐藏世界状态或其他身体。收费后能量均为整数刻度，64 刻度为 1 单位。新生初始能量 32,768 刻度。输出的数字动作没有三维语义。对抗、迁移和因果结果以后续封存报告为准。

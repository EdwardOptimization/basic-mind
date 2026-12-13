# 冻结后的说明材料

校准前清单 `frozen.sha256` 覆盖[协议](PROTOCOL.md)、全部执行代码、选取和核对程序、输入及硬件请求。未对其中任何文件做更改。以下资料随后补齐，可从既有得分和程序直接生成。

- [CELL.md](CELL.md) 解释编译后的状态布局、动作与结算顺序、各头输入和休眠边界。
- [RULECARD.md](RULECARD.md) 列出手工入选行与参数含义、每份初始化的胜出幅度及在其他校准批中的名次。只查对应行，未做跨批投票。
- [MECHANISM.md](MECHANISM.md) 分解每出生净盈余的食物、损伤、基础、维护、预演、运动和截零差异。它在本机开发分揭晓之后增加，仅作解释。

可在 [REPLAY.md](REPLAY.md) 的空输出目录中一并执行以下复算。

```bash
python -B audit/cards.py . "$target"
python -B audit/account.py . "$target"
for p in RULECARD.md MECHANISM.md bills.csv
do
    cmp "$p" "$target/$p"
done
```

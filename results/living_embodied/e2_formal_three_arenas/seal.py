from runner import *
from prepare import digest,dna,e
from stats import spec
from audit import physical_check
import datetime
assert not any(Path(p).exists() for p in ('LOCK.md','raw/preformal.sha256','raw/lives'))
frozen();physical_check()
subprocess.run([sys.executable,'-B','hand.py','verify'],check=True)
warm=Path('../l1b_living_quadruped/raw/warm.pt')
cal=json.load(open('raw/cal.json'));dev=json.load(open('raw/dev.json'))
cfg=json.load(open('raw/masks.json'))
assert cfg==dict(front=[1,3],rear=[5,7],hex12=[1,3,5,7])
base=[r for r in cal if r['knees']==cfg['hex12']]
for sample in [base,dev]:
 assert [r['seed'] for r in sample]==list(DEV) and all(r['knees']==cfg['hex12'] and r['healthy_up']>0 and r['max_pen']<15 for r in sample)
health=np.mean([r['healthy'] for r in base]);inj=np.mean([r['injured'] for r in base])
assert health>=350 and inj<80 and inj<=.35*health and min(r['min_up'] for r in base)>0
assert all(r['update']==0 and r['diff']==0 for r in dev)
lock=f"""# E2-Formal | 正式开封前一次锁定

本机 UTC {datetime.datetime.now(datetime.timezone.utc).isoformat()}。正式种子 601–616 尚未生成任何轨迹或随机输入。原 DNA 先于本轮 Hex12 构建已存在，执行前核对，控制器无搜索、无改参。哈希可验证字节一致性，不能单独证明历史上从未见过某形态。未见指原选育期未包含本轮 Hex12 或后膝组合，开发已运行 Hex12，正式只检验未用过的种子。原 E1c 的 schedule 允许单后膝和交叉配对。本次不审阅白名单外历史。

|冻结项|SHA-256|
|---|---|
|DNA 52 × float32，208 B|{digest(dna)}|
|Quad8 warm.pt|{digest(warm)}|
|Hex12 warm_hex12.npz|{digest('raw/warm_hex12.npz')}|
|原 core.hpp|{digest(e/'core.hpp')}|
|维度参数版|{digest('core.hpp')}|

raw/preformal.sha256 封存本文件、全部 E2 源码、编译产物、环境、权重、只读依赖和开发记录。L1e 专属文件仅由 hand.py 子进程校验 raw/hand_hashes.json 内的逐文件 SHA。任何正式运行先校验。raw/lives 仅可新建，单条独占创建，禁止删种、补跑挑选、重训或改门控。

## 开发与形态

Quad8 原环境 XML。Hex12 在 x=0 增加左右各一腿，腿序前、中、后，每对先负 y 后正 y，髋膝交替。相同关节限位、kp 16、力限 ±4、阻尼 .36、臂惯量 .003、半径 .024、摩擦 .9/.005/.0001，初始接触 0，初始压入 0 mm。健康 Hex12 从随机初始化 PPO 320 轮，每轮 256×64，仅训练种子 1–8；健康一步变化预测器用同一批训练流的后续观测，按逐维 RMS 归一化。actor 50→128→128→12，pred 62→128→128→50，另有 50 维 scale 和原传感器所需的预测误差 err。训练进程未读取 DNA。继承 Quad8 的 3N+14 零力矩观测、浮点控制和延迟。core.hpp 只替换 N_ACT、N_OBS 和底座预测器宽度（原 Quad 为 64，Hex 按委托为 128），相同编译参数下与原头文件对照。开发出现过调用点差异，Quad 两侧均禁内联后实际动作、门和参考状态逐位复核通过。Hex 未变。

101–104 共四颗，仅按 Frozen-Base 校准。raw/cal.json 列出前中、中后、前后、六膝四种选项。选前中四膝，四条全程直立。四种子均值为判据，健康 {health:.6f}，伤期 {inj:.6f} mm/s，损失 {(1-inj/health)*100:.3f}%，健康直立 100%，健康最大压入 {max(r['healthy_pen'] for r in base):.4f} mm，全程最大 {max(r['max_pen'] for r in base):.4f} mm。102 单颗伤期超过 80。先写 masks，再测 EvoDNA，不根据 DNA 结果换损伤。

|种子|健康|Base 伤期|Base 伤首秒|Evo 伤期|健康更新/动作差|风暴开门拍|翻倒|恢复末次开门结束 ms|静默差|
|---|---|---|---|---|---|---|---|---|---|
"""
for b,d in zip(base,dev):
 lock+=f"|{d['seed']}|{b['healthy']:.3f}|{b['injured']:.3f}|{b['first_s']:.3f}|{d['injured']:.3f}|{d['update']:.0f}/{d['diff']:.0f}|{d['storm']}|{int(d['min_up']<=0)}|{d['back_ms']}|{d['silent_diff']:.0f}|\n"
lock+="""
103 翻倒，30000 表示到末拍仍在开门。开发失败也不改 DNA。

## 正式协议

- 各场同样 16 个 s=601..616。前膝 Quad8 [1,3] 有 EvoDNA、Explore-Frozen、Frozen-Base、RandomDNA、L1e-HandRef。后膝 Quad8 [5,7] 和 Hex12 [1,3,5,7] 各前三臂。共 176 条，保留所有翻倒。
- 标准 MuJoCo 4.2.0 C++ FP64，elliptic，50 Hz，每拍 4×5 ms。prev_u × .68 延迟一拍，零初始动作。观测为关节位置、.05 倍关节速度、上次动作、up_z、负 up、.2 倍陀螺、体坐标速度、高度和目标 cos/sin/距离。目标流 default_rng(s) 均匀角度及 0.6–1 m 距离。每拍速度为换靶前距离减少量 ×50，换算 mm/s，距离 <.22 m 计捕靶。无人工翻倒罚分。
- [0,30) 健康，[30,60) 继承 E1c 风暴，20000+s 生成的传感高斯标准差 .0005 与外力 .2 N 同乘 10；[60,300) 坏通道 gear=0、阻尼 10 不可逆至统一修复；[300,330) 复原。伤后 early [30,60)、late [180,240)、pure [210,240)，pure 关闭 OU、停突触和均值更新，原门控仍运行，环境噪声维持常态。captures 为 240 秒伤期总数。伤首 15 秒按 1 秒分箱。
- EvoDNA 与 Explore-Frozen 使用相同 50000+s 的逐拍 N×18 float32 标准正态创新，后者禁突触写入，反馈路径可能分化。RandomDNA 取 default_rng(80000+s).normal(0,.36,52)，经原 decode。Frozen-Base 仅健康 actor。L1e 仅独立子进程，原门、低维基底和 Stream，pure 置零 xi 停更。
- C0 对照原头文件 16500 拍，十万组奇对称及零输入，两个形态各一条开发生命用假力矩覆盖观测与行动阶段。主控制器无离线 PCA、反传、经验回放。另由独立 C++ 从逐拍动作回放 176 条，逐拍 qpos/qvel 的整条 SHA-256 相等，速度绝对误差 <1e-8 m/s，逐子步检查坏通道广义驱动力矩为零，逐子步与坏动作加噪影子逐位比较 qpos/qvel。EvoDNA 计实际更新拍前向加学习墙时，排除物理，汇总及逐生命 p99 <.2 ms。verify.py 独立复算。
- C5 逐拍 up_z≤0 曾出现即翻倒。健康直立、开门、更新、同输入健康 actor 动作按位差，风暴开门拍数，未翻倒生命恢复后末次开门拍结束 ms（无开门为 0，30000 右删失），全程静默逐位差。另列 pure 中位数、≥40 数、对 Frozen-Base 均差。敏感性对整条曾翻倒的臂将伤期各终点含捕靶置零，全套再算，仅作敏感性。

## 十项唯一主检验

按 s 配对，EvoDNA 减下列臂。两侧配对 t，另去精确零、绝对差并列均秩、枚举全部 2^m 符号，以绝对有符号秩和不小于实测的概率为双侧 p。全零 p=1。两列各跨全部 10 项 Holm，均差严格正且两列校正 p 均 <.05 才通过。95% 配对 t 区间仅单项展示。逐项判断，同组全过才称该组完整通过。C0、C5 不进家族。

|编号|组|考场|对手|终点|
|---|---|---|---|---|
"""
for i,(a,b,k) in enumerate(spec,1):lock+=f'|{i}|C{1+(i>3)+(i>6)+(i>8)}|{a}|{b}|{k}|\n'
with open('LOCK.md','x') as f:f.write(lock)
files=[p for p in Path('.').iterdir() if p.is_file()]+list(Path('raw').glob('*'))+[dna,warm,Path('../l1e_lowdim_synergy_stream/quad_env.py')]+[e/k for k in ['weights.py','core.hpp','sim.py','native.cpp','policy.py','validate.py','handref.py','build.sh']]
with open('raw/preformal.sha256','x') as f:
 for p in sorted(files):f.write(f'{digest(p)}  {p}\n')
checkseal()
print(digest('raw/preformal.sha256'))

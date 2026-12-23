from gate import *
s=gate()
assert s==json.loads(Path('results/gate.json').read_text()) and s['minutes']<=65
assert not any(Path('raw').glob('g*.npz'))
with open('LOCK.initial.md','x') as out:
 print("""# B3b 训练前锁定 · Gate 0 PASS

仅使用四训练体。A 关闭镜像，B 开启。门测沿用 B3 的 777 号初始 B 前 16 份 × 8101、8102，第 601 至 1200 拍合并三分量的单轨 Pearson r，32 条中位数逐体须大于 0.05。零策略与无驱动全程保持且 |K|、|均值| <0.01。逐子步断驱力矩为零，零溢出。Quad8 和 Hand20 各用 500 拍同输入，双臂各前三份，动作差 <1e-5，48 次置换及外值 ±1000 差为零，第二拍起缩放差 <0.01。静态审查见 gate.audit。六线计时用 384 候选各两世界各臂平铺三份，两臂各域有正 S。GPU 四体热跑总秒数乘 100 加 10% 余量限 65 分钟，正式演化硬限 80 分钟。

## 选育与统计预注册

每臂 101、202、303，各 100 代，每代 384 × 两世界 × 四训练体。世界 100000+2g+[0,1]。第 1..25 代固定 phi，后 36 维从零中心、0.28 标准差开始。第 26..100 代继承后段，前 40 维从先验均值、零速度、0.03 标准差开始，限 [0.005,0.08]。逐线公布 25→26 群体平均与最佳适应度变化，和此前单代变化范围比较。换世界的变化只作描述。

每拍 4 × 5 ms，腿手输出分别乘 0.68、0.32。24 秒探索，12 秒六向读出，腿另静止 3 秒。30 秒断驱期前后各 15 秒同序。腿以 [vx,vy,0.20 wz] 投影，手用 2 dot(w,z)/(w²+1+1e-8)，每段略过前 10 拍，失稳拍计零。平衡分为三轴均值的 0.25 加三轴正部几何均值的 0.75。域内对两体与世界平均 U³(K_bal m+0.7 K_late)，腿 m=0.5+0.5 exp(-5 RMS_eq)，手 m=1。两域分别除以 0.06、0.15 后截至 [-1,3] 得 l,h。适应度为 (l+h)/2，若和为正再乘 0.25+0.75 sqrt(max(0,l)max(0,h))。

取 25、40、55、70、85、100 代更新后中心与当代最佳，以四训练体 38201..38208 原生 FP64 选优。六冠军冻结和同夹具复验通过后才可开封。盲考沿用 B2b，腿 32、手 16 配对世界，双臂原生 cone=1，腿另测重载和再接，手测全 14 方向。每体恒意图断驱与假手术，B 另测 NoPlastic、WrongIntent、DoubleScale、MirrorOff。双侧精确 Wilcoxon，先在同世界平均三进化种子的 B−A，再删零并列平均秩。八个标称体完整 K（腿平衡分，手 K14）和损伤 DiD（可塑晚减早再减冻结晚减早），加三种重载腿完整 K，全局 19 项 Holm 0.05。其余均描述，不据盲项选优。

## 实测
```json""",json.dumps(s,indent=2),'\n```',sep='\n',file=out)
with open('initial.sha256','x') as f:
 subprocess.run(['sha256sum','LOCK.initial.md','PRIORS_LEDGER.md',*sorted(Path('raw').iterdir()),'results/gate.json','results/parity.json',*sorted(p for p in Path('.').iterdir() if p.suffix in ('.py','.sh','.hpp','.cpp','.cu'))],stdout=f,check=True)

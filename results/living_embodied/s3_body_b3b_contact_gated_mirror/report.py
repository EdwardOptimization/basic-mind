import csv
from pathlib import Path
from sealed import bodies
r={(a['body'],a['arm']):a for a in csv.DictReader(open('results/summary.csv')) if a['seed']=='all'}
labels=['Quad8','Crawler6','Hex12','球16','圆角块20','球24','圆角块24','异形块24']
def table(headers,keys,idx=range(8),arms='AB'):
 print('| 身体 | 臂 | '+' | '.join(headers.split())+' |')
 print('|---|---|'+'---:|'*len(keys.split()))
 for i in idx:
    for arm in arms:
        row=r[list(bodies)[i],arm]
        def fmt(k):
            x=float(row[k])
            if k in ('life','strict','read_hold'):return f'{x:.1%}'
            if k.endswith('_mm_s'):return f'{x:.2f}'
            if abs(x)<.00005:return '0.0000'
            return f'{x:.4f}'
        print('| '+labels[i]+' | '+arm+' | '+' | '.join(map(fmt,keys.split()))+' |')
 print()
print("""# B3b · 镜像提高球体转动得分，未获得全向操控能力

**19 项预注册比较中有 2 项通过全局 Holm 校正。** 开启镜像的 B 臂相对关闭镜像的 A 臂，Hand16 球体 K14 提高 0.06796，未见 Hand24 90 g 球体提高 0.04184，校正后 p 均为 0.00116。两种球体在三个配对演化种子上的均值差均为正。提升集中于 Z 轴。五种手部条件两臂合计 480 次完整测试，无一次满足全 14 向严格标准。腿部、重载、非球物体和八项损伤适应比较均未检出显著优势。

![六图汇总](figures/s3_body_b3b_contact_gated_mirror.png)

## 训练、冻结和推断范围

- [门测锁](LOCK.initial.md)中的四体原生前向相关中位数依次为 0.2442、0.2359、0.1865、0.0903。Hand20 越过 0.05。受体饱和与四维前向基同时改变，无法分离两项贡献，也未单独验证 B3 失败的原因。反射与资格迹保留 RMS 归一化的 dq、load。304 B 仅计 76 个 float32，[先验账本](PRIORS_LEDGER.md)另列手工解释器与出生先验。
- 两臂各 101、202、303，384 个体 × 2 世界 × 4 身体 × 600 代次，共 1,843,200 条训练轨迹。RTX 5080 记录 2557.66 秒，零溢出，约束峰值 96、Newton 峰值 17，33,177,600,000 次断驱通道子步力矩检查为零。零策略与断驱动保持率全部 100%。门测和冻结后动作误差峰值为 3.18×10⁻⁶、1.48×10⁻⁶，置换和外值误差为零。夹具比较同输入动作，GPU 物理为 cone=0，原生为 cone=1。
- [第 26 代解冻](results/cliff.csv)时 phi 标准差 0.03、速度清零。B 三线群体均值改变 −0.0091、−0.0293、−0.0155，均在此前单代波动范围内。A 三线均值及六线最佳分上升。每代换世界，不能单独归因于解冻。
- 用 38201–38208 原生选出[六个冠军](LOCK.md)，冻结并通过夹具后才[开封](UNSEAL.md)。腿 9101–9132，手 9201–9216。同一冠军跨身体复用，无再选育。每个世界先平均三个配对种子的 B−A，再作双侧精确 Wilcoxon，去零、并列平均秩，19 项全局 Holm，α=0.05。推断针对这组六冠军在配对世界中的表现，独立演化重复每臂仅 3 个。其余指标仅描述。见[检验表](results/paired_holm.csv)与[逐种子总表](results/summary.csv)。

## 腿部 · 标称、重载和再接

X、Y 为按目标符号对齐的双向均速（mm/s），Yaw 为 rad/s。平衡分 K 使用 0.20 倍角速度与平移匹配，三轴均值占 25%，非负部分几何均值占 75%。严格通过要求六向均正、读出全程直立、静止段 RMS <0.05。U 为全程直立比例，ATP 为单位通道平均动作平方。重载将躯干质量与惯量乘 2.5。
""")
table('K X Y Yaw cos6 严格 静止RMS U ATP 重载K','K X_mm_s Y_mm_s Yaw_rad_s cos6 strict stop_rms life ATP heavy',range(3))
print("""Hex12 上 B 提高 0.00296，校正后 p=1。重载 Crawler6 的未校正 p=0.0175，校正后为 0.2968。三个腿身 B 的平均静止 RMS 均高于严格阈值。

## 手部 · 14 向完整读出

K14 平均六个基轴方向和八个斜向，K3 仅用基轴构成三轴平衡分。方向分按目标符号对齐，负值代表平均逆向。手掌读出保持率和全程保持率各组均 100%，两臂所有条件严格率均 0%。两种圆角块的翻面率、翻面段占比、翻面且严格通过率全部为零。翻面要求一个方向段持续在掌内且首尾朝上面改变。
""")
table('K14 K3 斜向 +X −X +Y −Y +Z −Z','K K3 diag Xp Xm Yp Ym Zp Zm',range(3,8))
print("""球24 与异形块24 均为 90 g，圆角块24 为 60 g。球24 上 B 的 Z 轴双向均分为 0.1908，X、Y 仅 0.0039、0.0046。斜向也包含 Z 分量，斜向得分上升无法证明三轴独立控制。

## 断驱与恢复

按 B3/B2b 实现，腿将一肢两通道传动比归零并增加阻尼，手关闭一指四个伺服通道。物理模型保留肢体与被动接触。30 秒断驱每个子步断驱力矩严格为零。早晚各 15 秒，顺序配对。DiD 为可塑组晚减早再扣除禁写组晚减早。腿随后恢复传动与阻尼 30 秒。下表均为平衡分。
""")
table('断早 断晚 禁写早 禁写晚 DiD 再接早 再接晚','early late noEarly noLate DiD reEarly reLate',range(3))
table('断早 断晚 禁写早 禁写晚 DiD','early late noEarly noLate DiD',range(3,8))
print("""## 冻结 B 的镜像与因果对照

前向、逆向相关和惊奇差取轨迹中位数。断驱附近固定意图，伤前两组相同，惊奇差为伤后 50 拍均值减假手术同期均值。断组与余组分别为被断和未断通道的前向权重范数均值，列出断前与 30 秒末。
""")
table('前向r 逆向r 惊奇差 断组前 断组后 余组前 余组后','fwd_median inv_median surprise_median WcutPre WcutPost WlivePre WlivePost',arms='B')
print("""权重范数并未在断驱通道一致下降。惊奇差对近零运动敏感，分母含归一化速度平方和与 1e−9。圆角块20、圆角块24、异形块24 的差值均值分别为 −3662、−5226、−5697，和中位数相差很大，不能据此断言可靠识别了损伤。

以下腿用 K、手用 K14。NoPlastic 从出生禁写，WrongIntent 在读出时轮换坐标，基轴对应 (d+2)%6，DoubleScale 将感觉量加倍，MirrorOff 以原 B 冠军从出生关闭镜像。0.0000 表示四舍五入至四位。
""")
table('B NoPlastic WrongIntent DoubleScale MirrorOff','K noplastic wrong double off',arms='B')
print("""球体关闭镜像后均分明显回落。传感加倍时八体完整读出与 B 一致。独立演化的 A 与关闭镜像的 B 使用不同遗传参数，回答的问题不同。

## 复核

在本目录运行 `python3 -B verify.py`，脚本切入指定 GPU 环境，从源码重编，校验各阶段锁和夹具，独立重建 600 次更新，逐位重放 2,304 条选优和 6,912 条盲考轨迹，重计 46,080,000 次盲考断驱通道子步断言并复算检验。首次日志打印 PASS 后外层命令返回 143，已留存 [首次日志](results/verify_first.log)。同一脚本完整重跑通过，见[验证日志](results/verify.log)和[退出码 0](results/verify.exit)。原始文件合计 9,218,065 字节，逐代保存域分、优化器状态及摘要，未重跑 GPU 物理。全包校验用 `sha256sum -c checksums.sha256`，不含运行缓存与清单自身。""")

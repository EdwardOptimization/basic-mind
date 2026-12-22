import runtime
from train import json,np,Path,utc,subprocess
def get(k):return json.load(open('results/'+k+'.json'))
assert get('pre')['passed'] and get('coverage')['passed']
assert all(r['passed'] and r['steady30']<=4 and r['active_min']>28 for r in get('probe').values())
assert Path('results/force.log').read_text().count('force check')==2
for records in get('physical').values():assert np.max(np.array(records)[:,2:])<1e-6
subprocess.run(['sha256sum','--quiet','-c','before.sha256'],check=True)
with open('LOCK.initial.md','x') as fp:
    fp.write(f'''# S2-S2 初始冻结
{utc()}，Gate 0 通过。修正前证据为 gate0_before_fslow 与 before.sha256。
仅使用两种训练体。坡度分量 2.5，正 y 侧为右，反侧 gear 0.25，中线保持 1。GPU FP32 与原生 FP64 均使用椭圆摩擦锥，每拍四个 5 ms 子步，四步均直立才计 U。初始四子步物理同式验证见 physical.json，精度差异单列。每段按段内拍号跳前 20 或 10 拍。
四臂共享 256 B 编码，训练上限 24。寻址场首拍初始化，随后每拍 0.04 低通，含纯读时的传感器滤波，快速反射不平滑。nov 系数 0.02，冷却 100。30 s 固定物理步态 ≤4，非盲 36 态最小 >28。Gate 0 见 results 下 probe、coverage、pre、force、physical。
PGPE 两重复各 512 对，100 代，噪声 0.35 线性降至 0.10。每生 9750 拍，两身体分别 U³ max(0,0.25 K1+0.75 K2) 后平均。每臂候选为两重复各 70、85、100 代更新后均值以及 61 至 100 代最佳个体。健康种子 7001 至 7016，两身体等权，按同式取均值，平手按序。四冠固定并通过工程检查前禁止解封。
正式配对种子 8101 至 8132，独立样本单位为种子，跨身体先等权。主指标为逐段纯读有符号 K 均值，直立门为全生 U ≥ 0.90，另报纯读 U。所有预设检验同一 Holm 家族，双侧精确配对符号秩，去零，等绝对值用平均秩。对照与容量比较在冻结前定稿。
''')
files=sorted([*Path('.').glob('*.py'),*Path('.').glob('*.hpp'),*Path('.').glob('*.cpp'),*Path('raw').glob('*'),*Path('results').glob('*'),Path('build.sh'),Path('LOCK.initial.md'),Path('before.sha256')])
with open('initial.sha256','x') as fp:subprocess.run(['sha256sum',*files],stdout=fp,check=True)

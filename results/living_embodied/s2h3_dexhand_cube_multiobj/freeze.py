from pipeline import *
from gate_audit.check import evidence
check('initial','native','training','champion')
subprocess.run(['sha256sum','--quiet','-c','native.sha256'],cwd='gate_audit',check=True)
q=evidence()
s=json.loads(Path('results/selection.json').read_text())
ids=s['ids']
assert ids==np.argmax(s['scores'],1).tolist()
assert np.array_equal(np.load('raw/champions.npz')['dna'],np.load('raw/evolution.npz')['candidates'].reshape(4,8,64)[np.arange(4),ids])
Path('LOCK.md').write_text('''# S2-H3 四冠冻结

8401–8416 训练域原生健康选冠。编号从零起，每重复依次为 g80、g100、g120、最佳个体。

'''+''.join(f'- {arms[a]} 选 {i}，健康均分 {s["scores"][a][i]:.9f}，256 B\n' for a,i in enumerate(ids))+'''
## 用户批准的复核修订

原实时夹具 D20 最大动作差 1.1697094e-5，未通过。原始输入、动作、源码与日志保留。新生成物理输入与锁定输入从第 13 拍不同。按用户明确批准，四冠全部复用 initial.sha256 中的 raw/math.npz 三套输入。原 FP32 GPU 对原生 FP64 最大动作差 8.820168e-6。再用同一 GPU 源码升精度，两套输入对原生均小于 3.4e-14。阈值 1e-5、训练实现、基因、物理、选冠和统计计划不变。此判定仅覆盖固定夹具。原核验脚本保存在 gate_audit，修订版使复核可确定重放。

'''+json.dumps(q,indent=2)+'\n')
seal('frozen',['LOCK.md','initial.sha256','native.sha256','training.sha256','champion.sha256','raw/input0.npz',*sorted(Path('raw').glob('health_*.npz')),*[f'{d}/{k}.{suf}' for k in q for d,suf in [('raw','npz'),('results','json')]],*sorted(Path('gate_audit').glob('*.*'))])
unlock()
print('four frozen; seal verified',utc())

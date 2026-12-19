from pathlib import Path
import json,hashlib
p=Path('run_b3c.py')
s=Path('invalid/run_b3c.py').read_text().replace('    prev = t.zeros_like','''    # Reproduce B3b's three-arm calibration GEMM at N3.
    if n==3:
        import copy
        pieces=[]
        for sl in [slice(0,3),slice(3,5)]:
            b=copy.copy(bank)
            b.res=copy.copy(bank.res)
            b.res.W,b.res.b=bank.res.W[sl],bank.res.b[sl]
            for key in ('base','high','sigma','delta','short','alpha','beta','mod'):
                setattr(b,key,getattr(bank,key)[sl])
            pieces.append(b)
    prev = t.zeros_like''').replace('        cost += bank.update(s[1:M], a[1:M], A, z[1:M], i, frozen)','''        if n==3:
            for b,sl in zip(pieces,[slice(1,4),slice(4,6)]):
                cost+=b.update(s[sl],a[sl],A,z[sl],i,False)
        else:
            cost += bank.update(s[1:M], a[1:M], A, z[1:M], i, frozen)''')
assert 'cost+=b.update' in s
p.write_text(s)
Path("LOCK.md").write_text(Path("invalid/LOCK.md").read_text()+"""
## 数值复现补记

首批 31 InDist N3 的 Global 命中 α 首拍偏差 1.19e-7，45 拍位移分叉。中止时第二批未完成。原锁、原脚本、输出与日志留在 invalid，均不计入配对统计。probe.py 用 dev1 权重及合成张量定位到 N3 校准矩阵批形状。仅 N3 把五臂快校准拆为 3+2，Global 与 B3b 同为三臂，按原方案重跑。每拍每臂仍 64 条，无追加选优，作废运行另计。其余冻结内容保持。
""")
cfg=json.load(open('invalid/frozen.json'))
for name in ['LOCK.md','run_b3c.py','amend.py','invalid/frozen.json','probe.py']:
    cfg['sha'][name]=hashlib.sha256(Path(name).read_bytes()).hexdigest()
Path('frozen.json').write_text(json.dumps(cfg,indent=2))

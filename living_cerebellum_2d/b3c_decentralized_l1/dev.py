from cortex_l2 import *
import numpy as np

params = [0.005, 0.6, 0, 0.01, 0]
base=json.loads(Path("../b3b_isomorphic_l2/frozen.json").read_text())["chosen"]
grid=[[.25,.6,.25,4,.002],[.5,.6,.3,6,.006],[1.,.8,.35,4,.01],[.5,.8,.2,4,.002]]
def zp(beta):
    return base[:5]+[beta]+base[6:]
@t.no_grad()
def run(seed, n, f):
    check_mode()
    assert seed in [1, 2] and n in [3, 4] and f in ["", "train"]
    B = 12
    net = load(seed)
    env = SoupEnv(seed, n, B, 600, f, 8)
    brains=[Cortex(env.A,B,[base]*4,[1]*4),Zero(env.A,B,[zp(x[-1]) for x in grid])]
    hp=local_hp(env.s,grid*2,env.A)
    ledger=[]
    prev = t.zeros(8, B, n, device=D)
    s = env.s.view(8, B, n, 8)
    bank = Causal(net, s, [params] * 8)
    rows = []
    for i in range(600):
        goal=t.cat([b.target(i) for b in brains],1)
        prev, cost = local(
            s,
            env.A,
            bank.predict,
            goal,
            prev,
            t.randn(2, K, B, n, device=D),
            base[1],
            base[2],hp,ledger,
        )
        x = env.x
        z = env.step(prev.flatten(0, 1)).view_as(s)
        cost += bank.update(s, env.actions[-1].view_as(prev), env.A, z, i, False)
        r = (reflex(z) >= 0.5).float()
        dx = (env.x - x).view(8, B)
        noise=candidates(B)
        alarm=t.cat([b.observe(i,xx,rr,mm,noise,False)[0] for b,xx,rr,mm in zip(brains,dx.chunk(2),r.chunk(2),bank.mod.chunk(2))])
        rows.append(
            t.stack(
                [
                    dx.mean(1) * 50,
                    r.mean((1, 2)),
                    alarm.mean(1),
                    t.cat([b.g for b in brains]).mean((1, 2)),
                    (
                        cost
                        + sum(b.peak for b in brains)
                        + sum(
                            a.abs().amax() for a in sum([b.state() for b in brains],[]) + list(bank.state())
                        )
                    ).expand(8),
                ]
            )
        )
        s = z
    assert ledger==[(32,6)]*1200
    data = t.stack(rows)
    assert t.isfinite(data).all()
    check_mode()
    return (
        t.stack(
            [
                data[300:, 0].mean(0),
                data[300:, 1].mean(0),
                data[:, 2].sum(0),
                data[:, 3].amin(0),
            ]
        )
        .cpu()
        .numpy()
    )


if __name__ == "__main__":
    results = []
    for seed in [1, 2]:
        for n in [3, 4]:
            for f in ["", "train"]:
                x = run(seed, n, f)
                print(seed, n, f, x, flush=True)
                results.append(x)
    rows = np.stack(results)
    score=rows[:,0].reshape(8,2,4).mean((0,1))
    Path("dev.json").write_text(json.dumps(dict(grid=grid,rows=rows.tolist(),score=score.tolist(),chosen=grid[score.argmax()],calls=calls,peak=t.cuda.max_memory_reserved()),indent=2))

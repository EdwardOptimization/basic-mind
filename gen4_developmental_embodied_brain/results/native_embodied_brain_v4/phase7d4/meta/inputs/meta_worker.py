"""Self-contained GPU inference and Darwinian selection in the development domain.

Run this file from the exported input directory. All model inputs are weights-only
tensors. Each genome is executed inside each of five independent recurrent members.
The agent reacts to the member prediction on the next action. No physics VM calls.
"""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import time
import sys

import numpy as np
import torch
import torch.nn.functional as F
from operators import (Core, Guard, LearnedGate, Recurrent, Summary, fast_zero,
                       local_response, local_offset, drive_basis, shock, hazard_parts, score_summary,
                       D_IMPACT, D_SUMMARY, free_coeff, dynamic_coeff, dose_profile)
from genome import decode, judgement, safety_filter

P = 32
C = 4
K = 6
A = 6
B = C * K
N = A + B
M = 5
T = 120
GENERATIONS = 32
ISLANDS = 12
SCALE = 10000
D = torch.float64


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def core_from_state(sd):
    # Stateless reconstruction uses the actual methods extracted from the online code.
    def affine(name):
        w, bias = sd[name + ".weight"], sd.get(name + ".bias")
        return lambda x: F.linear(x, w, bias)

    def readout(name):
        a, b, d = [affine(name + "." + str(j)) for j in (0, 2, 4)]
        return lambda x: d(F.silu(b(F.silu(a(x)))))

    core = Core()
    for k, t in sd.items():
        if "." not in k:
            setattr(core, k, t)
    core.cell = [readout("cell." + str(i)) for i in range(3)]
    core.aim, core.hand = readout("aim"), readout("hand")
    core.predict, core.bridge = affine("predict.0"), affine("bridge")
    gate = Guard()
    gate.k_wrist_raw = sd["spinal_guard.k_wrist_raw"]
    gate.k_tip_raw = sd["spinal_guard.k_tip_raw"]
    core.spinal_guard = gate.forward
    mlp = LearnedGate()
    mlp.fc1, mlp.fc2 = affine("mlp_gate.fc1"), affine("mlp_gate.fc2")
    core.mlp_gate = mlp.forward
    return core


class OnlineModel(Recurrent):
    def __init__(self, params):
        self.par = params
        for k, v in params.items():
            if "." not in k:
                setattr(self, k, v)

    def outcome(self, signals):
        base = self.initial.expand(M, -1, -1)
        vel = torch.cat([base[:, :, None, 5:8], signals[:, :, :-1, 5:8]], 2)
        feat = drive_basis(self.ctx.expand(M, -1, -1), base, signals[..., -4:], vel, self.response)
        bank = self.par

        def layer(inp, key):
            return torch.baddbmm(bank[key + ".bias"][:, None], inp, bank[key + ".weight"].transpose(1, 2))

        h = F.silu(layer(feat, "hh.net.0"))
        o = layer(F.silu(layer(h, "hh.net.2")), "hh.net.4")
        return (o * bank["hh.std"][:, None] + bank["hh.mean"][:, None]).clamp_min(0.)


def stratified(seed, panel):
    """One task and proposal slate per panel, common to all competing descendants."""
    rng = np.random.default_rng(np.random.SeedSequence([951317, seed, panel]))
    return rng


class Furnace:
    def __init__(self, payload, device, size=P):
        self.device, self.size = device, size
        def put(t):
            return t.to(device=device, dtype=D)

        self.core = core_from_state({k: put(v) for k, v in payload["core"].items()})
        self.data = {k: put(v) for k, v in payload["c"].items()}
        self.wm = OnlineModel(self.data)
        self.examples, self.actions, self.slopes = map(put, payload["windows"])
        self.cn = [np.flatnonzero(payload["c"]["initial"][:, k].numpy() > .6) for k in (23, 24)]
        self.n = size * N
        self.cnt = size * B
        self.idx = torch.arange(size, device=device)[:, None] * N
        self.ix = (self.idx + torch.arange(B, device=device)).reshape(-1)
        self.wm.initial = self.data["initial"].new_zeros(self.cnt, 42)
        self.wm.offset = self.data["offset"].new_zeros(M, self.cnt, 288)
        self.wm.ctx = self.data["ctx"].new_zeros(self.cnt, 32)
        self.g = self.examples.new_zeros((M, self.n, 32))
        self.gated = tuple(self.g.split(1, -1))
        zero = lambda *d: self.examples.new_zeros((M, self.n, *d))
        self.hidden = [zero(48), zero(48), zero(1)]
        self.local = [zero(*v.shape) for v in fast_zero()]
        self.theta, self.x = zero(12), zero(42)
        self.href = self.x.new_zeros((M, self.cnt, 96))
        self.window = self.x.new_zeros((A, 88))
        self.labels = torch.arange(A, device=device) % 3
        self.deriv = self.slopes.index_select(0, self.labels).transpose(0, 1).reshape(M*A, 26, 22)
        self.graph = None
        self.rolls = 0
        self.timer = 0.
        self.assign(np.zeros((size, 32), np.int8), 297, 0)

    def assign(self, programs, seed, panel, validate=False):
        stream = stratified(seed, panel)
        # Reserve the last four per cue and eight per family for the candidate tournament.
        sel = np.concatenate([stream.choice(a[-4:] if validate else a[:-4], C // 2, replace=False)
                              for a in self.cn])
        idx = torch.as_tensor(sel, device=self.device).repeat_interleave(K).repeat(self.size)
        for key, dim in (("offset", 1), ("ctx", 0), ("initial", 0)):
            getattr(self.wm, key).copy_(self.data[key].index_select(dim, idx))
        noise = stream.normal(size=(C, K, 12)).clip(-1.6, 1.6) * .72
        noise[:, 0] = 0.
        noise = torch.tensor(noise.reshape(B, 12), device=self.device, dtype=D)
        rows = idx[:B]
        par = self.data["pc"][rows]
        width = self.data["std"][rows]
        cmd = torch.maximum(torch.minimum(par + width * noise, self.data["hi"][rows]),
                            self.data["lo"][rows]).clamp(-1., 1.)
        cmd[::K] = par[::K]
        self.distance = ((cmd-par)/(width+.04)).square().mean(-1).view(1,C,K)
        ids = stream.integers(24, 32, size=A) if validate else stream.integers(0, 24, size=A)
        ids = torch.as_tensor(ids, device=self.device)
        ref, u = self.examples[self.labels, ids], self.actions[self.labels, ids]
        self.positions = ref
        nxt = torch.cat((ref[:, 1:], ref[:, -1:]), 1)
        self.series = torch.cat((ref, u, nxt), -1).transpose(0, 1).contiguous()
        self.theta[:, self.ix] = cmd.repeat(self.size, 1)[None]
        self.x.copy_(torch.cat((self.wm.initial[:B], ref[:, 0]), 0).repeat(self.size, 1))
        self.codes = torch.from_numpy(decode(programs)).to(self.device, dtype=D)
        self.g.copy_(self.codes[:, None, :].expand(-1, N, -1).reshape(self.n, 32))
        for item in (*self.hidden, *self.local, self.href):
            item.zero_()
        self.window.copy_(self.series[0])

    def transition(self):
        core = self.core
        x = self.x
        u, hf, hs, latch, _ = core.control_genes(x, *self.hidden, self.theta, self.g)
        correction = local_offset(u, x, hf, self.local, 1., self.gated, 1., torch)
        u = (u + correction).clamp(-1., 1.)
        cx, cu = x.index_select(1, self.ix), u.index_select(1, self.ix)
        # C is fully autonomous. Every head has its own action, memory and predicted feedback.
        pred, rise, peak, h = self.wm.tick(cx, cu, self.href)
        # A/B local response around a real arc. Force and velocity deviations feed back in full.
        ax = x.view(M, self.size, N, 42)[:, :, B:]
        au = u.view(M, self.size, N, 4)[:, :, B:]
        w = self.window
        z = torch.cat((ax[..., :22] - w[:, :22], au - w[:, 42:46]), -1)
        residual = torch.bmm(z.transpose(1, 2).reshape(M*A, self.size, 26), self.deriv)
        residual = residual.view(M, A, self.size, 22).transpose(1, 2)
        delta = .94 * .35 * torch.tanh(residual / .35)
        z1 = w[:, 46:68] + delta
        ab = torch.cat((z1[..., :10], z1[..., 10:12].clamp(0., 1.), z1[..., 12:21].clamp(-1., 1.),
                        z1[..., 21:22].clamp(0., 1.), w[:, 68:88].expand(M, self.size, -1, -1)), -1)
        observed = torch.cat((pred.view(M, self.size, B, 42), ab), 2).view(M, self.n, 42)
        updated = local_response(x, u, observed, hf, self.local, core.response, 1., .88, 1., self.gated, torch)
        coeff = free_coeff(self.wm.initial[...,21:22], self.wm.inverse)
        cs = torch.cat((pred, (rise + shock(cx, cu, pred, coeff)) * .5, peak, cu), -1)
        def view(k):
            return self.local[k].view(M, self.size, N, -1)[:, :, B:]
        impact = shock(ax, au, ab, dynamic_coeff(view(4), core.response), view(2)[..., :3])
        vs = torch.cat((ab[..., :10], impact, au), -1)
        self.x.copy_(observed)
        self.href.copy_(h)
        for stored, new in zip((*self.hidden, *self.local), (hf, hs, latch, *updated), strict=True):
            stored.copy_(new)
        return cs, vs

    def compile_transition(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.transition()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.outputs = self.transition()
        self.graph = graph

    def score(self, signals, servo):
        sizes = (M, self.size, C, K)
        cue = self.wm.initial[:, 22:26]
        y = Summary.forecast_stats(signals, self.wm, cue).view(*sizes, D_SUMMARY)
        intent = cue.view(self.size, C, K, 4)
        charge = (signals[..., -4:-1] * signals[..., 5:8]).abs().sum(-1).mean(-1).view(*sizes)
        # Leave one dynamics member strictly out of candidate ranking. Score it using a
        # fixed physical tariff. No genome can relax its own fitness tariff or use flags.
        progress, penalty = score_summary(y, intent, self.wm.risk_law)
        net = progress - 2.70 * penalty - .10 * charge
        g = self.codes[:, None, None, :]
        # The shadow multiplier acts on a kinematic proxy in the outer loop.
        # No unmetered empty-hand MuJoCo samples are available in training.
        smooth = (.5 * signals[..., :60, -4:].square().mean((-1, -2)) +
                  signals[..., :60, -4:].diff(dim=-2).square().mean((-1,-2))).view(*sizes)
        picked = []
        picks = []
        for i in range(M):
            rest = torch.cat((y[:i], y[i+1:]), 0)
            table = judgement(rest, intent, self.distance.expand(self.size, C, K), g, hazard_parts, self.wm.risk_law)
            merit, safe = safety_filter(table, table[..., :1, :], g)
            # Prior trust margin. There is no physical shadow environment during evolution.
            own = torch.cat((smooth[:i], smooth[i+1:]), 0).mean(0)
            merit = merit - g[..., 31] * (own - own[..., :1]).relu()
            idx = merit.argmax(-1)
            usable = merit.amax(-1) > merit[..., 0] + g[..., 0, 30]
            idx = torch.where(usable, idx, 0)
            picked.append(net[i].gather(-1, idx[..., None]).squeeze(-1))
            picks.append(idx)
        branches = torch.stack(picked).mean((0, 2))
        # Multi-stage sensorimotor progress as distance to the demonstration's
        # reached endpoints, plus realized travel toward them. No action-imitation reward.
        pos = servo[..., [28, 58, 88, 118], :3]
        goal = self.positions[:, [29, 59, 89, 119], :3]
        start = self.positions[:, :1, :3]
        progress_ab = (goal-start).norm(dim=-1) - (pos-goal).norm(dim=-1)
        doses = servo[..., 10:10+D_IMPACT]
        summary = torch.cat((pos[..., 0, :2], dose_profile(doses[..., :8,:]),
                             dose_profile(doses[...,8:,:])), -1)
        harm = sum(hazard_parts(summary, self.wm.risk_law)).sum(-1)
        work = (servo[..., -4:-1] * servo[..., 5:8]).abs().sum(-1).mean(-1)
        ab = 3.5 * progress_ab.mean(-1) - 2.7 * harm - .10 * work
        infant_a_b = ab.view(M, self.size, 2, 3).mean((0, 2))
        return torch.cat((infant_a_b, branches[:, None],
                          torch.stack(picks).ne(0).double().mean((0, 2))[:, None]), 1)

    def run(self, programs, seed, panel, validate=False):
        self.assign(programs, seed, panel, validate)
        cseq, aseq = [], []
        for t in range(T):
            self.window.copy_(self.series[t])
            self.graph.replay()
            cseq.append(self.outputs[0].clone())
            aseq.append(self.outputs[1].clone())
        ret = self.score(torch.stack(cseq, -2), torch.stack(aseq, -2)).cpu().numpy()
        self.rolls += 1
        if not np.isfinite(ret).all():
            raise ArithmeticError("nonfinite reward")
        return ret

def population(island):
    rng = np.random.default_rng(np.random.SeedSequence([2655801, island]))
    p = rng.integers(-36, 37, size=(P, 32), dtype=np.int8)
    p[0] = 0
    return p


def reproduce(progs, scores, island, generation):
    """All ranking follows only robustly aggregated net physical returns."""
    rng = np.random.default_rng(np.random.SeedSequence([15413, island, generation]))
    elite = progs[np.argsort(-scores, kind="stable")[:8]]
    parents = rng.integers(8, size=(2, P))
    pair = np.where(rng.integers(2, size=progs.shape), elite[parents[0]], elite[parents[1]])
    jumps = rng.random(progs.shape)
    delta = ((jumps < .13) * rng.integers(-4, 5, size=progs.shape)
             + (jumps < .035) * rng.integers(-24, 25, size=progs.shape))
    child = np.clip(pair.astype(int) + delta, -96, 96).astype(np.int8)
    child[:4] = elite[:4]
    return child


def selection(result):
    # Equal physical-panel weights. Clip the influence of any single easy
    # family, and protect against a concentrated regression on the worst panel.
    value = result[:, :4]
    center = np.median(value, axis=0)
    delta = .12 * np.tanh((value - center) / .12)
    robust = center.mean() + .8 * delta.mean(1) + .2 * delta.min(1)
    return np.rint(robust * SCALE).astype(np.int64)


def evolve(engine, island, dest):
    progs = population(island)
    curve, nextgen, cash = [], [], []
    start = time.perf_counter()
    for j in range(GENERATIONS):
        # Two slates per generation. The last generation reuses the same broad
        # training tournament across all islands, separate from final calibration.
        draws = 6 if j == GENERATIONS-1 else 2
        values = np.mean([engine.run(progs, 1000+j, k) for k in range(draws)], 0)
        scores = selection(values)
        curve.append(values)
        cash.append(scores)
        nextgen.append(progs)
        progs = reproduce(progs, scores, island, j)
        if j in (0, 7, 15, 23, 31):
            print("generation", island, j, int(scores.max()), float(scores.mean()), flush=True)
    path = dest / f"line{island:02d}.npz"
    with path.open("xb") as target:
        np.savez_compressed(target, population=nextgen, returns=curve, fitness=cash, champion=progs[0])
    print("island", island, "done", sha(path), "seconds", round(time.perf_counter()-start, 3), flush=True)


def verify_generation(path):
    island = int(path.stem[-2:])
    p = population(island)
    with np.load(path, allow_pickle=False) as d:
        assert d["population"].shape == (GENERATIONS, P, 32)
        scores = d["fitness"]
        for g, (gen, values, money) in enumerate(zip(
                d["population"], d["returns"], scores, strict=True)):
            np.testing.assert_array_equal(gen, p)
            np.testing.assert_array_equal(selection(values), money)
            p = reproduce(p, money, island, g)
        np.testing.assert_array_equal(p[0], d["champion"])
    return p[0]


def tournament(engine, source, dest):
    finalists = np.stack([verify_generation(source / f"line{i:02d}.npz") for i in range(ISLANDS)])
    slate = np.zeros((P, 32), np.int8)
    slate[1:ISLANDS + 1] = finalists
    # The zero genome is always a paired comparator, never selected as an alternative arm.
    table = np.stack([engine.run(slate, 78718, k, True) for k in range(16)])
    np.testing.assert_array_equal(selection(table.mean(0))[ISLANDS+1:],selection(table.mean(0))[0])
    table = table[:, :ISLANDS+1]
    ranking = selection(table.mean(0))
    pick = int(ranking[1:].argmax() + 1)
    with (dest / "tournament.npz").open("xb") as target:
        np.savez_compressed(target, codes=slate[:ISLANDS+1], returns=table, fitness=ranking, chosen=pick)
    print("TRAIN-DOMAIN TOURNAMENT", ranking, "chosen", pick, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lineages", nargs="+", type=int, default=[])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    assert args.lineages or args.source or args.probe
    args.output.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    run = dict(device=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
               torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
               input_hash=sha("inputs.sha256"), lineages=args.lineages, start=time.time(),
               generation_count=GENERATIONS, population=P, ensemble=M, horizon=T, scale=SCALE)
    print(run, flush=True)
    for row in Path("inputs.sha256").read_text().splitlines():
        digest, name = row.split()
        assert sha(name) == digest
    payload = torch.load("policy_and_dynamics.pt", map_location="cpu", weights_only=True)
    furnace = Furnace(payload, "cuda")
    furnace.compile_transition()
    parity = furnace.run(population(23), 46415, 2)
    print("control probe", selection(parity).tolist(), flush=True)
    np.save(args.output / "probe.npy", parity)
    for i in args.lineages:
        evolve(furnace, i, args.output)
    if args.source:
        tournament(furnace, args.source, args.output)
    run.update(seconds=time.time()-run["start"], end=time.time(), population_rolls=furnace.rolls,
               peak_bytes=torch.cuda.max_memory_allocated())
    (args.output / "device.json").write_text(json.dumps(run, indent=2))
    print("DONE", run, flush=True)


if __name__ == "__main__":
    main()

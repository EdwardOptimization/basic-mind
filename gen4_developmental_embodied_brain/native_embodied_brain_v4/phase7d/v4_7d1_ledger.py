"""7C-bis simulator accounting and measured 7D-1 arithmetic on the live control path."""

from collections import Counter
import numpy as np
from torch.utils.flop_counter import FlopCounterMode

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import GlobalSimLedger as GlobalSimLedger
from .v4_7d1_brain_agent import local_response


def measure_array_update(agent, sample, u):
    """Instrument the actual update on a shape-identical input, including reductions.

    As in 7C-bis, count a scalar clip as one operation. Add one for the single
    scalar division forming the learning rate per hidden coordinate.
    """
    count = Counter()

    class Trace(np.ndarray):
        def __array_ufunc__(self, fn, method, *args, **kwargs):
            x = [np.asarray(a) if isinstance(a, Trace) else a for a in args]
            if "out" in kwargs:
                kwargs["out"] = tuple(np.asarray(a) for a in kwargs["out"])
            y = getattr(fn, method)(*x, **kwargs)
            n = np.size(y)
            amount = np.size(x[0]) - n if method == "reduce" else n
            count[fn.__name__ + "." + method] += int(amount)
            return np.asarray(y).view(Trace)

        def __array_function__(self, fn, types, args, kwargs):
            if fn is np.concatenate:
                return fn([np.asarray(x) for x in args[0]], **kwargs).view(Trace)
            if fn is np.clip:
                count["clip"] += int(args[0].size)
                return np.clip(np.asarray(args[0]), *args[1:], **kwargs).view(Trace)
            return super().__array_function__(fn, types, args, kwargs)

    a = np.asarray(sample[:22], dtype=np.float32)
    inputs = (a, u, a, agent._last_h_fast_np, agent.W_fast, agent.brake)
    ref = local_response(*inputs, agent.fast_lr, agent.fast_decay)
    trial = local_response(*(v.view(Trace) for v in inputs), agent.fast_lr, agent.fast_decay)
    assert all(np.array_equal(a, np.asarray(b)) for a, b in zip(ref, trial, strict=True))
    count["scalar_step_div"] += 1
    return dict(count)


def feedback_ops(a, h, pressures=3, positions=5):
    """Independent dimensional derivation of the arithmetic count."""
    motion = positions + 2
    salience = 6 * pressures + 2 * (pressures - 1) + 5
    mismatch_and_brake = 5 * a + (1 + 4 * a) + 4 * a
    eligibility_and_update = 3 * h + 6 * a * h + 1
    return motion + salience + mismatch_and_brake + eligibility_and_update


def trace_split_policy_step_flops(agent, obs_sample):
    agent.reset_episode()
    with FlopCounterMode(display=False) as act:
        u = agent.act(obs_sample)
    a = int(u.size)
    nf = tf = 0
    na = a
    counts = {}
    if hasattr(agent, "on_step_feedback"):
        with FlopCounterMode(display=False) as feedback:
            agent.on_step_feedback(obs_sample, u, obs_sample)
        tf = int(feedback.get_total_flops())
        a, h = agent.W_fast.shape
        na = 2 * a * h + 2 * a
        counts = measure_array_update(agent, obs_sample, u)
        nf = sum(counts.values())
        assert nf == feedback_ops(a, h), (nf, counts, feedback_ops(a, h))
    ta = int(act.get_total_flops())
    agent.reset_episode()
    return dict(
        torch_act_gemm_conv_flops=ta,
        torch_feedback_gemm_conv_flops=tf,
        torch_total_gemm_conv_flops_per_step=ta + tf,
        numpy_act_dynamic_est_flops=na,
        numpy_feedback_dynamic_est_flops=nf,
        numpy_total_dynamic_est_flops_per_step=na + nf,
        numpy_feedback_trace=counts,
        accounting_note="Torch FlopCounterMode covers registered GEMM/conv operations. "
        "NumPy counts two ops per MAC, one per clip or elementary function. "
        "Unregistered Torch elementwise work and memory traffic are excluded.",
    )

"""Dynamic arithmetic, at the same policy/feedback boundary as the upstream instrument."""

from collections import Counter
import numpy as np
from torch.utils.flop_counter import FlopCounterMode
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import GlobalSimLedger as GlobalSimLedger
from .v4_7d3_brain_agent import local_offset, local_response


def instrument(fn, *inputs):
    """Trace every NumPy ufunc over the actual dimensions, including reductions and clips."""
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
                y = fn(*(np.asarray(s) if isinstance(s, Trace) else s for s in args), **kwargs)
                count["clip"] += int(y.size)
                return y.view(Trace)
            return super().__array_function__(fn, types, args, kwargs)

    def traced(item):
        if isinstance(item, tuple):
            return tuple(map(traced, item))
        return item.view(Trace) if isinstance(item, np.ndarray) else item

    ref, test = fn(*inputs), fn(*traced(inputs))
    assert all(np.array_equal(a, np.asarray(b)) for a, b in zip(ref, test, strict=True))
    return dict(count)


def readout(u, obs, features, state, reference, g, prebrake):
    # The only numpy arithmetic in the native command path, after Torch control.
    adjustment = local_offset(u, obs, features, state, reference, g, prebrake)
    return (np.clip(u + adjustment, -1.0, 1.0),)


def trace_split_policy_step_flops(agent, obs_sample):
    agent.reset_episode()
    with FlopCounterMode(display=False) as act:
        u = agent.act(obs_sample)
    tf = 0
    command = {"clip": int(u.size)}
    feedback_counts = {}
    if hasattr(agent, "on_step_feedback"):
        x = np.asarray(obs_sample[:22], dtype=np.float32)
        state = agent.local_state()
        command = instrument(readout, u, x, agent._last_h_fast_np, state, agent.reference, agent.core.g, agent.core.prebrake)
        feedback_counts = instrument(
            local_response,
            x,
            u,
            x,
            agent._last_h_fast_np,
            state,
            agent.core.response.numpy(),
            agent.fast_lr,
            agent.fast_decay,
            agent.reference, agent.core.g,
        )
        with FlopCounterMode(display=False) as feedback:
            agent.on_step_feedback(obs_sample, u, obs_sample)
        tf = int(feedback.get_total_flops())
    ta = int(act.get_total_flops())
    na, nf = sum(command.values()), sum(feedback_counts.values())
    agent.reset_episode()
    return dict(
        torch_act_gemm_conv_flops=ta,
        torch_feedback_gemm_conv_flops=tf,
        torch_total_gemm_conv_flops_per_step=ta + tf,
        numpy_act_dynamic_est_flops=na,
        numpy_feedback_dynamic_est_flops=nf,
        numpy_total_dynamic_est_flops_per_step=na + nf,
        numpy_act_trace=command,
        numpy_feedback_trace=feedback_counts,
        accounting_note="Torch FlopCounterMode covers registered GEMM/conv operations. "
        "NumPy counts actual ufunc outputs, n-1 for a reduction, one per clip, sign or elementary function. "
        "Unregistered Torch elementwise work and memory traffic are excluded.",
    )

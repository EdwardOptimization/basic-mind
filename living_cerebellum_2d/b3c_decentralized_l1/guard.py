from controllers import *

t.set_grad_enabled(False)
calls = dict(grad=0, backward=0)


def forbid(name):
    def stop(*a, **kw):
        calls[name] += 1
        raise RuntimeError(name)

    return stop


t.Tensor.backward = t.autograd.backward = forbid("backward")
t.autograd.grad = forbid("grad")


def check_mode():
    assert not t.is_grad_enabled() and not any(calls.values())
    assert (
        t.are_deterministic_algorithms_enabled()
        and not t.backends.cuda.matmul.allow_tf32
        and not t.backends.cudnn.allow_tf32
    )
    assert t.get_default_dtype() == t.float32 and t.cuda.max_memory_reserved() < 3e9

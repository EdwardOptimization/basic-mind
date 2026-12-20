import time, sys
import jax, jax.numpy as jnp, evosax, mujoco
from mujoco import mjx

sys.path.insert(0, "../l1e_lowdim_synergy_stream")
import quad_env

print(jax.__version__, mujoco.mj_versionString(), jax.devices())
assert jax.default_backend() == "gpu"
m = mujoco.MjModel.from_xml_string(quad_env.xml())
model = mjx.put_model(m)
for batch in [256, 2048, 8192]:
    d = jax.vmap(lambda _: mjx.make_data(model))(jnp.arange(batch))

    def step(d, t):
        u = 0.4 * jnp.sin(t * 0.1 + jnp.arange(batch)[:, None] + jnp.arange(8))
        d = jax.vmap(mjx.step, in_axes=(None, 0))(model, d.replace(ctrl=u))
        return d, jnp.all(jnp.isfinite(d.qpos)) & jnp.all(jnp.isfinite(d.qvel))

    f = jax.jit(lambda d: jax.lax.scan(step, d, jnp.arange(400)))
    for i in range(3):
        t = time.monotonic()
        d, ok = jax.block_until_ready(f(d))
        print(
            batch,
            i,
            batch * 400 / (time.monotonic() - t),
            bool(ok.all()),
            float(d.time.mean()),
        )
        assert ok.all()

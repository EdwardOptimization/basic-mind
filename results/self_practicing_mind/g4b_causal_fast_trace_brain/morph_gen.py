import numpy as np
import mujoco as mj


def model(seed, n):
    r = np.random.default_rng(seed)

    def vary(x):
        return x * r.uniform(0.75, 1.25)

    a, b, c = map(vary, [0.16, 0.16, 0.045])
    vec = lambda x: " ".join(map(str, x))
    xml = f'''<mujoco><compiler angle="radian"/><option timestep=".005" integrator="implicitfast" iterations="30"/>
 <default><geom friction="{r.uniform(0.5, 1.4)} .005 .001" solref=".010 1" solimp=".95 .99 .001"/>
 <joint limited="true" range="-.85 .85" damping=".45" stiffness=".35" armature=".022"/></default>
 <worldbody><geom type="plane" size="0 0 .1"/><body pos="0 0 1"><freejoint/>
 <geom type="box" size="{a} {b} {c}" mass="{vary(1.4)}"/>'''
    motors = ""
    for k, count in enumerate([1, 2, 2] if n == 5 else [2] * (n // 2)):
        ang = k * 4 * np.pi / (n if n != 5 else 6) + r.uniform(-0.22, 0.22)
        x, y = np.cos(ang), np.sin(ang)
        p = [a * x, b * y, 0]
        for l in range(count):
            length = vary(0.32 if count == 1 else 0.16)
            theta = (
                r.uniform(0.95, 1.3) if l == 0 and count == 2 else r.uniform(0.45, 0.75)
            )
            d = length * np.array(
                [x * np.sin(theta), y * np.sin(theta), -np.cos(theta)]
            )
            name = f"j{k}_{l}"
            xml += f'<body pos="{vec(p)}"><joint name="{name}" axis="{-y} {x} 0"/><geom type="capsule" size=".021" fromto="0 0 0 {vec(d)}" mass="{vary(0.14)}"/></body>'[
                :-7
            ]
            motors += f'<motor joint="{name}" gear="{vary(3.5)}"/>'
            p = d
        xml += "</body>" * count
    return mj.MjModel.from_xml_string(
        xml + "</body></worldbody><actuator>" + motors + "</actuator></mujoco>"
    )

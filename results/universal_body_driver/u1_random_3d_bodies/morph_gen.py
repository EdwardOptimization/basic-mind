import numpy as np
import mujoco as mj

assert mj.mj_versionString() == "4.0.0"


def vec(x):
    return " ".join(map(str, x))


names = ["Rand", "Quad8", "Hex12", "Mantis7"]


def make(kind, seed, attempt):
    r = np.random.default_rng([seed, names.index(kind), attempt])
    u = r.uniform
    if kind == "Rand":
        L = int(r.integers(2, 7))
        while True:
            counts = r.integers(1, 3, L)
            if 4 <= sum(counts) <= 10:
                break
        root = u(0.102, 0.176)
        radius = u(0.046, 0.069)
        mass = u(0.54, 1.1)
        offset = u(-0.6, 0.6)
    else:
        counts = {"Quad8": [2] * 4, "Hex12": [2] * 6, "Mantis7": [2, 2, 2, 1]}[kind]
        root, radius, mass = 0.17, 0.061, 1.32 if kind == "Mantis7" else u(0.65, 1.1)
    L0 = u(0.115, 0.155)
    start = -0.24 if kind == "Mantis7" else -root
    stop = 0.10 if kind == "Mantis7" else root
    xml = f'''<mujoco><compiler angle="radian"/><option timestep=".0025" integrator="implicitfast" cone="elliptic"/>
 <default><geom friction="{u(0.45, 1.15)} .005 .0001" solref=".006 1" solimp=".97 .995 .001" contype="1" conaffinity="3"/></default>
 <worldbody><geom type="plane" size="0 0 .1" contype="2" conaffinity="1"/>
 <body pos="0 0 .6"><freejoint/><geom type="capsule" size="{radius}" fromto="{start} 0 0 {stop} 0 0" mass="{mass}"/>'''
    motors = ""
    i = 0
    for j, c in enumerate(counts):
        if kind == "Rand":
            a = offset + 2 * np.pi * j / L + u(-0.22, 0.22)
            pos = [
                root * np.cos(a) * u(0.75, 1.05),
                radius * np.sin(a) * u(0.75, 1.05),
                u(-0.02, 0.015),
            ]
        for k in range(c):
            m = u(0.11, 0.2)
            if k:
                pos = end
            if kind == "Rand":
                b = a + u(-0.62, 0.62)
                tilt = u(0.98, 1.42) if c == 2 and not k else u(0.55, 1.05)
                end = (
                    u(0.103, 0.146)
                    * (1.45 if c == 1 else 1)
                    * np.array(
                        [
                            np.sin(tilt) * np.cos(b),
                            np.sin(tilt) * np.sin(b),
                            -np.cos(tilt),
                        ]
                    )
                )
                axis = r.normal(0, 0.19, 3) + np.eye(4, 3)[r.integers(4)]
                m = u(0.084, 0.215)
            elif kind == "Mantis7":
                if not k:
                    pos = [
                        [0.16, 0, 0],
                        [-0.08, 0.046, 0],
                        [-0.072, -0.047, 0],
                        [-0.153, 0.025, 0],
                    ][j]
                end = L0 * np.array(
                    [
                        [1.21, 0.12, -0.72],
                        [0.45, -0.09, -1.06],
                        [-0.41, 0.63, -0.81],
                        [0.17, 0.23, -0.96],
                        [0.18, -0.73, -0.74],
                        [-0.41, -0.18, -1.01],
                        [-0.26, 0.14, -1.79],
                    ][i]
                )
                axis = [
                    [0.13, 1, 0.15],
                    [0, 1, 0.22],
                    [1, 0.2, 0],
                    [0, 1, 0.1],
                    [1, 0, 0.3],
                    [0.1, 1, 0],
                    [1, 0.25, 0.1],
                ][i]
                if i == 6:
                    m *= 2
            else:
                s = (-1) ** j
                if not k:
                    pos = [
                        np.linspace(-0.14, 0.14, len(counts) // 2)[j // 2],
                        s * 0.045,
                        0,
                    ]
                end = L0 * np.array(
                    [
                        -0.35 if k else 0.35,
                        s * (0.15 if k else 0.72),
                        -0.95 if k else -0.75,
                    ]
                )
                axis = [0, 1, 0] if k else [1, 0, 0]
            xml += f'<body pos="{vec(pos)}"><joint name="j{i}" axis="{vec(axis)}" range="-1.22 1.22" armature=".003" stiffness="{u(0.55, 0.95)}" damping="{u(0.075, 0.12)}"/><geom type="capsule" size=".026" fromto="0 0 0 {vec(end)}" mass="{m}"/>'
            motors += f'<motor joint="j{i}" gear="{u(1.7, 2.3)}"/>'
            i += 1
        xml += "</body>" * c
    return (
        xml + "</body></worldbody><actuator>" + motors + "</actuator></mujoco>",
        list(map(int, counts)),
    )

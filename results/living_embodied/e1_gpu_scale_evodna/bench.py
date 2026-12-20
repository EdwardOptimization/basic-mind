import ctypes as c, mujoco

print(mujoco.mj_version(), mujoco.mj_versionString())
b = c.CDLL("./native.so").bench
b.restype = c.c_double
for i in range(3):
    print(b())

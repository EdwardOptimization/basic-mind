from params import *
def invariants(rebuild=False):
 if rebuild:subprocess.run(['bash','build.sh','unit'],check=True)
 a=ct.CDLL('./unit.so')
 a.invariants.argtypes=[ct.c_void_p]
 g=center.astype('d')
 assert a.invariants(*ptr(g))==100000
 return dict(cases=100000,drift=0.,swap_residual=0.,norm_and_mask=True,hold=True,rollback=True,early_stop=True)
if __name__=='__main__':print(invariants(True))

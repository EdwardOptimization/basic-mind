from common import *
shell=[*e3[:3],0.045,0.034,10,4,.0]
center=np.r_[shell,e3[13:17],60,1.6,.95,24,8,.15,.035,.04,1.5,1.5,.23,.83,.45,.34,9,.94,.85,.05,.105,.11,.16,.65].astype('f')
assert center.shape==(34,)

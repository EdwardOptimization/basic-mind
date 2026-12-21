from run import *
a=ct.CDLL('./trace2.so')
assert a.init8()==0
f=a.trace;f.argtypes=[ct.c_void_p]*5;f.restype=None
x=np.empty((32,16500,8))
args=(np.r_[e3,extra].astype('d'),*weather(3001,8,8),x)
f(*ptr(*args))
for i,y in enumerate(x):
 z=y[15010:];z=z[z[:,4]>0]
 if len(z):print(i, len(z),z.min(0),z.max(0))
print('gain activity stats')
q=x[:,3000:15000,:].reshape(-1,8)
print(np.percentile(q[q[:,4]>0],[1,10,50,90,99],axis=0))

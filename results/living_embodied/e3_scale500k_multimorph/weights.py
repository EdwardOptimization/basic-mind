import collections,zipfile,pickle,hashlib,io,numpy as np
def load():
 path='../l1b_living_quadruped/raw/warm.pt'
 data=open(path,'rb').read()
 assert hashlib.sha256(data).hexdigest()=='d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d'
 z=zipfile.ZipFile(io.BytesIO(data))
 class Read(pickle.Unpickler):
  def find_class(self,module,name):
   if name=='OrderedDict':return collections.OrderedDict
   if name=='FloatStorage':return np.float32
   if name=='_rebuild_tensor_v2':return lambda store,offset,shape,stride,*_:np.ndarray(shape,'<f',store,offset*4,tuple(i*4 for i in stride))
   raise ValueError(name)
  def persistent_load(self,info):
   return z.read('warm/data/'+info[2])
 return Read(io.BytesIO(z.read('warm/data.pkl'))).load()
if __name__=='__main__':
 w=load()
 for k in ['actor','pred']:
  for key,v in w[k].items():print(k,key,v.shape,v.min(),v.max(),v.std(),v.ravel()[:8])
 print(w['scale'],w['err'],w['n'])

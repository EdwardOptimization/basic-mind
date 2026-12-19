import numpy as np,sys
for path in sys.argv[1:]:
 f=np.load(path)
 v=f["data"][...,0].reshape(12,50,-1,24).mean(1)
 h=f["plans"][...,2]
 print(path,f["accuracy"][:2].mean(1))
 for i in range(0,len(v[0]),2):
    print(i,'v',v[:,i].mean(1).round(),'by sign',[(round(v[:2,i][h[:2,i]*s>0].mean(),1)) for s in (1,-1)],'h',h[:,i].mean(1).round(1),'red',f['data'][:,i,:,1].mean().round(3))

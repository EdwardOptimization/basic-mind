from run_l1b import *
def diagnostic(s):
    a=run(ARMS[0],s,dict(lr=.0001,threshold=1000))['trace']
    print(s,[np.round(np.percentile(b[:,6],[10,50,90,100]),3).tolist() for b in np.split(a,[1500,3000,12000])],flush=True)
if __name__=='__main__':
    for s in [1,2]:diagnostic(s)

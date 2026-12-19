from fastenv import *
with t.no_grad(),t.cuda.stream(t.cuda.Stream()):
    env=FastEnv(1,4,T=20)
    x=t.stack([env.s]+[env.step(a) for a in env.U.transpose(0,1)])
    print((x-sim(1,4,24,20)[0]).abs().max())

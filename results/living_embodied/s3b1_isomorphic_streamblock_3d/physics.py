import warp as wp,mujoco_warp as mw,mujoco as mj,numpy as np,time
assert (mj.__version__,mw.__version__,wp.__version__)==('4.2.0','4.2.0','1.20.1')
wp.init()
wp.set_device('cuda:0')
assert '5080' in wp.get_device().name
class Physics:
 def __init__(self,name,w):
    c=mj.MjModel.from_xml_path('raw/'+name+'.xml')
    c.opt.cone=0
    self.n=c.nu
    self.m=mw.put_model(c)
    self.m.opt.warn_overflow=0
    self.d=mw.make_data(c,nworld=w,njmax=128,naconmax=w*10)
    self.stream=wp.Stream()
    self.w=w
    self.reset()
 def reset(self):
    mw.reset_data(self.m,self.d)
    mw.forward(self.m,self.d)
 def tick(self):
    for i in range(4):mw.step(self.m,self.d)
 def capture(self):
    self.tick()
    wp.synchronize()
    with wp.ScopedStream(self.stream):
        with wp.ScopedCapture() as cap:self.tick()
        self.graph=cap.graph
 def run(self,ticks):
    with wp.ScopedStream(self.stream):
        for _ in range(ticks):wp.capture_launch(self.graph)
    wp.synchronize()
if __name__=='__main__':
 for body in ['quad','crawler']:
    obj=Physics(body,2304)
    obj.capture()
    obj.run(20)
    t=time.perf_counter()
    obj.run(300)
    print(body,(time.perf_counter()-t)/300,obj.d.qvel.numpy()[0],obj.d.overflow.numpy().max())

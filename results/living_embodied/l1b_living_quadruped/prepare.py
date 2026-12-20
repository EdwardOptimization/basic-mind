from gate import *
from warm import fit
import time,os
while not os.path.exists('raw/ppo0_580.pt'):time.sleep(4)
time.sleep(1)
score,k,pair=select(0)
print(k,pair,flush=True)
t.save(load(0,k).state_dict(),'raw/innate_base.pt')
fit()

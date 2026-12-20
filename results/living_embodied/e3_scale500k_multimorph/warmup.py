import gpu8, numpy as np, time,shutil
st=time.monotonic()
q=gpu8.Engine(2048,range(1,17))
print('loaded',time.monotonic()-st,shutil.disk_usage('.'),flush=True)

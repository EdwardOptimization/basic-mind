from shared import *
def run(file):
 return subprocess.Popen([sys.executable,'-Bu',file+'.py'],stdout=open('raw/'+file+'.log','w'),stderr=subprocess.STDOUT)
def watch():
 while not Path('raw/freeze.sha256').exists():
  time.sleep(4)
  if not Path('raw/freeze.sha256').exists() and 'Traceback' in Path('raw/train.log').read_text():raise RuntimeError('train')
 a=run('assess')
 while not Path('raw/track64.npy').exists():time.sleep(3)
 time.sleep(2)
 g=run('gpu_audit')
 assert a.wait()==0
 print('assessment done')
 assert g.wait()==0
 print('benchmark done')
if __name__=='__main__':watch()

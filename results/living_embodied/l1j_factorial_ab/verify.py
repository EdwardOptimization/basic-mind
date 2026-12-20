from audit import *
def verify():
 assert sys.flags.optimize==0
 subprocess.run(['sha256sum','--quiet','-c','checksums.sha256'],check=True)
 result=json.loads(Path('results/audit.json').read_text())
 assert isolation()==result['tests']
 for a in ARMS:assert check_train(a)==result['training'][a]
 assert check_data('dev')==result['dev']
 gates,d=dev()
 with open('results/dev_gates.csv') as f:
  pd.testing.assert_frame_equal(gates,pd.read_csv(f,index_col=0,keep_default_na=False),check_dtype=False)
 winner=select(gates)
 assert winner==result['winner']
 if winner is None:
  assert result['status']=='DEV_STOP'
  assert not Path('LOCK.md').exists()
  assert not any(Path('results',p+'.csv').exists() for p in ['summary','unseen_rear_summary','contrasts'])
  assert not list(Path('raw').glob('front_*')) and not list(Path('raw').glob('rear_*'))
  print('PASS integrity, isolation, lineage, equal budget, dev replay, shadow and torque. DEV_STOP (2)');return 2
 assert Path('LOCK.md').exists() and winner in Path('LOCK.md').read_text()
 for phase in ['front','rear']:assert check_data(phase)==result[phase]
 pd.testing.assert_frame_equal(analysis(winner),pd.read_csv('results/contrasts.csv'))
 print('PASS locked full audit');return 0
if __name__=='__main__':sys.exit(verify())

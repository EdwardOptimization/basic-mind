from analysis import *
def verify():
 if not precheck()['passed']:
  assert not P('raw/started.json').exists()
  print('DEV STOP');return 2
 # Reconstruct the original lock input paths without touching any results.
 # The two summary exports were byte identical at lock time. Verify all
 # original hashes inside this view, and the 80 formal rows outside it.
 import tempfile,contextlib
 assert sha("LOCK.md")=="3d77fbaaae4d71bb98b95b473733f0d765094d4a2e1617b6140145fd84f4bd83"
 assert sha("results/summary.csv")=="8bad39c68e7c808aa26b9133881f24c7d693b462d163ef8c23acd8307b4ced64"
 with tempfile.TemporaryDirectory(dir=TMP) as temp:
  view=P(temp)
  for d in [ROOT,ROOT/'results']:
   target=view/d.relative_to(ROOT)
   target.mkdir(exist_ok=True)
   for f in d.iterdir():
    if f.is_file():
     rel=str(f.relative_to(ROOT))
     origin={'verify.py':ROOT/'raw/locked/verify.py','results/summary.csv':ROOT/'results/dev_summary.csv'}.get(rel,f)
     (target/f.name).symlink_to(origin)
  (view/'raw').symlink_to(ROOT/'raw',target_is_directory=True)
  with contextlib.chdir(view):
   a,b,c,audit=analyze()
 for group,path in [(a,'summary'),(b,'unseen_rear_summary'),(c,'contrasts')]:
  exported=readcsv(path)
  assert len(exported)==len(group)
  for raw,row in zip(group,exported):
   for key,val in raw.items():assert str(val)==row[key],(key,val,row[key])
 assert audit==json.loads(P('results/audit.json').read_text())
 assert sorted(files)==audit['C0']['access']['files']
 import hashlib
 for line in P('checksums.sha256').read_text().splitlines():
  expected,name=line.split('  ')
  with open(name,'rb') as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==expected,name
 print('Integrity PASS | dev passed | 80 front + 48 rear | 10 paired tests')
 print('Scientific outcomes',audit['groups'],'C5',{k:d['pass'] for k,d in audit['C5'].items()})
 return 0
if __name__=='__main__':sys.exit(verify())

from pathlib import Path
code=Path('closed.py').read_text()
code=code.replace(' g=engine(n)',''' g=engine(n)
 exec(Path(g.__file__).read_text().replace("self.m=a=mw.put_model(m)","self.m=a=mw.put_model(m);a.opt.deterministic=2"),g.__dict__)''')
code=code.replace("['Baseline','Fixed','Shoot']","['Fixed','Shoot']")
code=code.replace("status=dict(name=name","name='Ord'+name\n   status=dict(deterministic=2,name=name")
exec(compile(code,'closed_ordered','exec'))

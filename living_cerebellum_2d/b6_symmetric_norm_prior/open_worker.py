"""Run sealed openloop concurrently. Only change the temporary filename."""
import deploy as d,inspect,time
assert d.sha('deploy.py')==d.Path('deploy.sha').read_text().strip()
assert all(d.sha(p)==h for p,h in d.cfg['sha'].items())
exec(inspect.getsource(d.save).replace('raw/temp.npz','raw/open-temp.npz'),vars(d))
while not d.Path('raw/fit35_3.json').exists():time.sleep(5)
with d.t.cuda.stream(d.t.cuda.Stream()):
    for label in reversed(d.sizes):
        if d.exists('track_35_Y5'):break
        d.openloop(label)

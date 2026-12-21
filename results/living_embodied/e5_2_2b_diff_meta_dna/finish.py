"""Complete the locked tests, including repeats only when pre-specified evidence warrants them."""
import json,os,subprocess
from run import suite,checks
from calibrate import calibrate
from analyze import main
from pathlib import Path
if __name__=='__main__':
    checks('initial','inputs','world','meta','deploy','qualified','zero','frozen')
    main()
    summary=json.loads(Path('results/summary.json').read_text())
    if summary['decision']['repeat']:
        arms=[]
        for i in [1,2]:
            if not Path(f'frozen{i}.sha256').exists():calibrate(i)
            checks('frozen'+str(i))
            arm='2B-repeat'+str(i)
            arms.append((arm,f'raw/{arm}.npz'))
        if not Path('results/repeats.csv').exists():suite('repeats',arms)
        main()
    subprocess.run([os.environ['G'],'-B','sequence.py','results/sequence.csv',*summary['unit']],check=True,
                   env=dict(os.environ,OMP_WAIT_POLICY='PASSIVE'))
    main()
    subprocess.run([os.environ['P'],'-B','figure.py'],check=True)
    subprocess.run([os.environ['P'],'-B','verify.py','--record'],check=True)

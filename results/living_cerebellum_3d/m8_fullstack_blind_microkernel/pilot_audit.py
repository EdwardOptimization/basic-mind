import inspect,verify
src=inspect.getsource(verify.audit)
src=src[:src.index('    read =')].replace('range(31, 36)','[31]')
exec(src,verify.__dict__)
verify.intervention()
verify.audit()
print('seed 31 checks done')

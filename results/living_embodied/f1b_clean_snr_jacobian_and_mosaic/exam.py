from run import check,group
from validate import preflight
def jobs():
 for n in ('initial','inputs','aligned','raw','frozen'):check(n)
 d=preflight()
 assert d['pass']
 s=d['selected']
 return [(t,arm,s['profile'],s['H'],2,6101,32) for t in (1,3,0,2) for arm in (2,3,4,5,1,0,6,7)]
if __name__=='__main__':group('exam',jobs())

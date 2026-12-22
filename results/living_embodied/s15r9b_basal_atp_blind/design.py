"""The three blocks form ONE 74-row family. Flags are freeze + 2*sparse."""
groups=['A','B','C','A-NoPlastic','B-NoPlastic','A-5Hz','B-5Hz','C-5Hz','C-5Hz-NoPlastic']
flags=[0,0,0,1,1,2,2,2,3]
arenas=['Quad10','Quad160','QuadGain','Crawler40','Hex170']
widths=[8,8,8,6,12]
masks=[10,160,0,40,170]
seeds=list(range(8101,8133))
windows=dict(birth=(0,20),storm=(20,40),pre=(50,60),wake=(60,70),adapt=(70,300),
             early_adapt=(70,150),late_adapt=(220,300),repair=(300,330))
nav=['waypoint_pass','waypoint_mm_s','Hex12_pass','cos6']
blocks=[
 ('50Hz',nav+['ATP_active','sum_p2','sigma2','remodel_late','wake_ratio'],[(1,0),(2,0),(2,1),(0,3),(1,4)]),
 ('5Hz',nav+['blind_td_share'],[(7,5),(7,6),(6,5),(7,8)]),
 ('cross',['waypoint_pass','waypoint_mm_s','cos6'],[(5,0),(6,1),(7,2)])]
tests=[(block,m,groups[a],groups[b]) for block,ms,pairs in blocks for m in ms for a,b in pairs]
assert len(set(tests))==len(tests)==74

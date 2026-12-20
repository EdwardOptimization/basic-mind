from pathlib import Path
legs=act=''
for i,(x,y) in enumerate(((.143,-.099),(.143,.099),(-.168,0))):
    side=(-1,1,0)[i]
    legs+=f"""<body pos="{x} {y} 0"><joint name="h{i}" axis="0 1 0"/>
    <geom fromto="0 0 0 {-0.075 if i==2 else 0} {side*.09} -.065"/>
    <body pos="{-0.075 if i==2 else 0} {side*.09} -.065"><joint name="k{i}" axis="1 0 0"/>
    <geom fromto="0 0 0 0 {side*.04} -.119"/></body></body>"""
    for j in 'hk':
        act+=f'<position joint="{j}{i}" kp="16" forcerange="-4 4"/>'
Path('raw/crawler.xml').write_text(f"""<mujoco model="Crawler6"><compiler angle="radian"/>
<option timestep=".005" gravity="0 0 -9.81" cone="elliptic" iterations="12"/>
<default><joint range="-.86 .86" damping=".36" armature=".003"/>
<geom type="capsule" size=".024" mass=".13" friction=".9 .005 .0001" solref=".009 1"/></default>
<worldbody><geom type="plane" size="0 0 .1"/>
<body pos="0 0 .212"><freejoint/><geom type="box" size=".17 .099 .045" mass="1.5"/>{legs}</body>
</worldbody><actuator>{act}</actuator></mujoco>""")

"""How forgiving is the grip? Picks a 24 mm block that is up to 4 mm away from where Evin thinks it is,
lying straight, turned 20 deg and turned 45 deg.   MUJOCO_GL=egl python test_grasp.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "code")]
import numpy as np, mujoco
from sim_robot import SimRobot
from evin import config
from evin.skills import Skills
s=SimRobot(); sk=Skills(s,config.load(os.devnull + '_'),log=lambda *a:None); tot={}
adr=s.m.jnt_qposadr[s.m.joint('cube_red').id]
for yaw in (0,20,45):
  for r in (.13,.16,.18):
    ok=0
    for dx in (-4,0,4):
      for dy in (-4,0,4):
        mujoco.mj_resetDataKeyframe(s.m,s.d,0); s._cmd=None; mujoco.mj_forward(s.m,s.d)
        for c in ('yellow','teal'): s.d.qpos[s.m.jnt_qposadr[s.m.joint('cube_'+c).id]]=-.5
        a=np.radians(yaw)/2; s.d.qpos[adr:adr+7]=[r+dx/1e3,dy/1e3,.012,np.cos(a),0,0,np.sin(a)]; mujoco.mj_forward(s.m,s.d)
        try: sk.pick([r,0,.012])
        except Exception as e: print('err',e); continue
        s.sleep(.5); ok+= s.object_pos('cube_red')[2]>.04
    tot[yaw, r] = ok
    print('block turned',yaw,'at',r,'->',ok,'/9',flush=True)
print("held", sum(tot.values()), "of", 9 * len(tot))

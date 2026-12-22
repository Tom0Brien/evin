"""How forgiving is the grip, and what does the twisting head add?   MUJOCO_GL=egl python test_grasp.py

Square blocks (24 mm) and long ones (24 x 24 x 60 mm), lying at different angles, up to 4 mm away from where
Evin thinks they are. Then the whole thing with the camera: find a long block, turn the head, put it in the tray."""
import copy, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "code")]
import mujoco
import numpy as np
from sim_robot import SimRobot
from evin import config
from evin.skills import Skills
import build_scene as S

sim = SimRobot(); cfg = copy.deepcopy(config.DEFAULTS); sk = Skills(sim, cfg, log=lambda *a: None)
m, d = sim.m, sim.d
adr = m.jnt_qposadr[m.joint("cube_red").id]
geom = m.body_geomadr[m.body("cube_red").id]

def put(x, y, yaw, long):
    """Reset, with only the red block on the desk. yaw: the way across its short side (deg)."""
    m.geom_size[geom] = [S.CUBE / 2, 0.030 if long else S.CUBE / 2, S.CUBE / 2]
    m.geom_rbound[geom] = np.linalg.norm(m.geom_size[geom]); m.geom_aabb[geom, 3:] = m.geom_size[geom]
    mujoco.mj_resetDataKeyframe(m, d, 0); sim._cmd = None
    for c in ("yellow", "teal"):
        d.qpos[m.jnt_qposadr[m.joint("cube_" + c).id]] = -0.5
    a = np.radians(yaw) / 2; d.qpos[adr:adr + 7] = [x, y, S.CUBE / 2, np.cos(a), 0, 0, np.sin(a)]
    mujoco.mj_forward(m, d)

if __name__ == "__main__":
    for long in (False, True):
        for twist in (False, True):
            ok = n = 0
            for yaw in ((0, 20, 45) if not long else (30, 60, 90)):
                for r in (0.13, 0.15):
                    for dx in (-4, 0, 4):
                        for dy in (-4, 0, 4):
                            put(r + dx / 1000, dy / 1000, yaw, long); n += 1
                            try:
                                sk.pick([r, 0, S.CUBE / 2], yaw if twist else None, long)
                            except ValueError:
                                continue
                            sim.sleep(0.5); ok += sim.object_pos("cube_red")[2] > 0.04
            print(f"{'long  ' if long else 'square'} block, {'head turned to match' if twist else 'head kept straight  '}: held {ok} of {n}", flush=True)
    sk.survey(); T = sk.locate_tag(cfg["targets"]["tray"]["tag"])
    cfg["targets"]["tray"]["offset"] = (np.linalg.inv(T) @ np.append(d.body("tray").xpos + [0, 0, 0.012], 1))[:3].tolist()
    ok = 0; cases = [(0.14, 0.03, 60), (0.13, 0.06, -50), (0.15, 0.0, 90), (0.11, 0.09, 15), (0.145, 0.05, -20), (0.12, 0.08, 100)]
    for x, y, yaw in cases:
        put(x, y, yaw, True)
        try:
            sk.pick_and_place("red", "tray"); ok += S.in_tray(sim.object_pos("cube_red"), d.body("tray").xpos)
        except Exception as e:
            print("  ", (x, y, yaw), e)
    print(f"long blocks found with the camera and put in the tray: {ok} of {len(cases)}")

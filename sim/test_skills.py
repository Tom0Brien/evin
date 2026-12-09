"""End-to-end skill tests in MuJoCo, running the robot code unchanged.

    MUJOCO_GL=egl python test_skills.py

1. tidy_up: find the coloured cubes with the head camera, beak them into the tray.
2. press_switch: teach the cooker's COOK lever relative to its tag, then press it ON.
3. watcher: arm the cooker watcher, trip the cooker (false OFF), check Evin presses it back ON;
   then nudge the cooker and do it again (vision keeps the press on target).
"""
import copy, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from sim_robot import SimRobot                   # noqa: E402
from evin import config, kinematics as K         # noqa: E402
from evin.skills import Skills                   # noqa: E402
from evin.watcher import Watcher                 # noqa: E402
import build_scene as S                          # noqa: E402

class Truth:
    """Stands in for the trained cooker classifier (tests the control loop, not the net)."""
    def __init__(self, sim): self.sim = sim
    def predict(self, img): return ("on" if self.sim.on else "off"), 0.99, {}

def teach_cooker(sim, sk):
    """What you do on the real arm with scripts/teach.py: rest the upper bill (beak open) on the lever."""
    s = sk.cfg["switches"]["cooker"]
    sim.arm_to(np.radians(s["observe_pose_deg"]), settle=0.5)
    T = sk.locate_tag(s["tag"])
    pitch = np.radians(s["pitch_deg"])
    sim.gripper(s.get("gripper", 1.0))
    tip = sim.lever_tip()
    u = tip - sim.d.body("lever").xpos; u[2] = 0; u /= np.linalg.norm(u)
    tip = tip + 0.004 * u            # rest the beak on the lever's free end, not its very edge
    p = tip + [0, 0, 0.04]
    sim.arm_to(K.ik(p, pitch, tool=K.PRESS))
    a0 = sim.d.qpos[sim.lever_adr]
    while sim.d.qpos[sim.lever_adr] > a0 - np.radians(0.5) and p[2] > tip[2] - 0.03:
        p = p - [0, 0, 0.001]
        q = sim.commanded(); q[:4] = K.ik(p, pitch, tool=K.PRESS); sim._send(q); sim.sleep(0.04)
    off = sk.teach_switch("cooker", T)
    sim.move_line(p, p + [0, 0, 0.04], pitch, tool=K.PRESS)
    return off

def main():
    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["watchers"]["cooker"].update(debounce_s=0.0, min_gap_s=0)
    sim = SimRobot()
    logs = []
    sk = Skills(sim, cfg, log=lambda m: (logs.append(m), print("  [skill]", m)))
    results = {}

    # tray target: what scripts/teach.py stores after you hover the beak over the tray
    sk.survey()
    T = sk.locate_tag(cfg["targets"]["tray"]["tag"])
    cfg["targets"]["tray"]["offset"] = (np.linalg.inv(T) @ np.append(sim.d.body("tray").xpos + [0, 0, 0.012], 1))[:3].round(4).tolist()

    print("\n=== 1. tidy up")
    r = sk.run("tidy_up", target="tray")
    tray = sim.d.body("tray").xpos
    inside = [c for c in ("red", "yellow", "teal") if np.all(np.abs(sim.object_pos(f"cube_{c}")[:2] - tray[:2]) < S.TRAY_HALF)]
    print("  result", r, "| cubes in tray:", inside)
    results["tidy_up"] = len(inside) == 3

    print("\n=== 2. teach + press the cooker switch")
    off = teach_cooker(sim, sk)
    print("  taught offset (tag frame, mm):", np.round(off * 1000, 1), "| cooker on:", sim.on)
    sk.run("press_switch", name="cooker")
    print("  after press: cooker on =", sim.on)
    results["press"] = sim.on

    print("\n=== 3. watcher: false OFF -> recover, twice, with the cooker nudged in between")
    w = Watcher("cooker", cfg["watchers"]["cooker"], sim, sk, Truth(sim),
                lambda m, lvl="info": print("  [watch]", m))
    ok = []
    for trial, nudge in enumerate([(0, 0), (0.010, -0.008)]):
        if trial:
            for b in ("cooker",):
                sim.m.body(b).pos[:2] += nudge
            print(f"  cooker nudged by {np.array(nudge)*1000} mm")
        w.arm(); w.stable = "unknown"; w._pending = None; w.actions = 0
        frame = None
        w.tick(frame); w.tick(frame)             # sees ON
        sim.trip()
        w.tick(frame); w.tick(frame)             # sees OFF -> acts (synchronously here)
        print(f"  trial {trial+1}: cooker on = {sim.on}, watcher mode = {w.mode}")
        ok.append(sim.on)
        w.disarm()
    results["watcher"] = all(ok)
    print("\nRESULTS:", results)
    return all(results.values())

if __name__ == "__main__":
    sys.exit(0 if main() else 1)

"""End-to-end check in MuJoCo using the real Pi code:
teach the press point -> cooker clicks off -> monitor detects the false OFF ->
vision-guided press -> cooker back ON. Then nudge the cooker and do it again.

    MUJOCO_GL=egl python test_pipeline.py
"""
import copy, os, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from sim_robot import SimRobot                       # noqa: E402
from ricebot import config, kinematics as K           # noqa: E402
from ricebot.vision import MarkerLocator, StateClassifier  # noqa: E402
from ricebot.press import PressController             # noqa: E402
from ricebot.monitor import Monitor                   # noqa: E402

class TruthClassifier:
    """Stands in for the trained net so this test isolates the control loop."""
    def __init__(self, sim): self.sim = sim
    def predict(self, img): return ("on" if self.sim.on else "off"), 0.99, {}

def main(use_onnx=False):
    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["aruco"]["size_m"] = 0.030
    cfg["monitor"].update(debounce_s=0.0, min_gap_between_recoveries_s=0)
    sim = SimRobot()
    clf = TruthClassifier(sim)
    if use_onnx:
        clf = StateClassifier(cfg["classifier"], rotate_how="ccw", base_dir=os.path.join(HERE, ".."))
    loc = MarkerLocator(cfg["aruco"])
    pc = PressController(sim, cfg, loc, clf, log=lambda s: print("  [press]", s))

    # --- teach: observe, then put the finger on the lever tip (what you do by jogging on the real arm)
    pc.observe()
    T = pc.locate_marker()
    print("tag found at", np.round(T[:3, 3] * 1000, 1), "mm (truth",
          np.round(sim.d.body("aruco_tag").xpos * 1000, 1), ")")
    tip = sim.lever_tip()
    sim.move_joints(K.ik(tip + [0, 0, 0.03])); sim.move_line(tip + [0, 0, 0.03], tip + [0, 0, 0.002])
    pc.teach_from_tool(T)
    sim.move_line(tip + [0, 0, 0.002], tip + [0, 0, 0.03])

    mon = Monitor(sim, pc, clf, cfg, log=lambda s: print("  [monitor]", s))
    results = []
    for trial, (dx, dy, yaw) in enumerate([(0, 0, 0), (0.012, -0.010, 6), (-0.008, 0.012, -5)]):
        if trial:
            sim.move_cooker(dx, dy, yaw)
            print(f"\n--- cooker nudged by dx={dx*1000:.0f} mm dy={dy*1000:.0f} mm yaw={yaw} deg")
        else:
            print("\n--- cooker in the taught position")
        # start a cook: press it ON, arm the monitor
        res = pc.press_until_on()
        print("initial press:", res, "| cooker on:", sim.on)
        mon.arm(); mon.stable = "unknown"; mon._pending = None
        for _ in range(3): mon.tick()
        sim.trip()
        print("cooker tripped -> on =", sim.on)
        t0 = time.time()
        mon.tick(); mon.tick()       # debounce 0 -> second tick commits the OFF and starts recovery
        while mon._busy.locked() and time.time() - t0 < 120:
            time.sleep(0.2)
        print("after recovery: cooker on =", sim.on, "| mode =", mon.mode)
        results.append(sim.on)
        mon.disarm()
        cv2.imwrite(f"/tmp/trial{trial}_overview.png", sim.frame("overview"))
    print("\nRESULTS:", results)
    return all(results)

if __name__ == "__main__":
    ok = main(use_onnx="--onnx" in sys.argv)
    sys.exit(0 if ok else 1)

"""Step 3: teach the observe pose and where the lever is (relative to the ArUco tag).

    python scripts/teach_press.py

Phase 1 (joint jog) - frame the cooker so the tag AND the lever/lights are in view:
    1/q base   2/w shoulder   3/e elbow   (+/-2 deg; hold shift for 0.5 deg)   enter = save pose
Phase 2 (finger jog, mm in robot frame) - rest the finger tip ON TOP of the lever's end,
lever in its UP (off) position:
    w/s +x/-x   a/d +y/-y   r/f up/down   (2 mm; capitals 0.5 mm)   enter = save
Lighting matters for the tag: avoid glare on it, and print it on matte paper.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ricebot import config, kinematics as K
from ricebot.robot import RealRobot
from ricebot.vision import MarkerLocator, StateClassifier
from ricebot.press import PressController
from calibrate_servos import getch

def main():
    cfg = config.load()
    r = RealRobot(cfg)
    pc = PressController(r, cfg, MarkerLocator(cfg["aruco"]), StateClassifier(cfg["classifier"]))
    try:
        q = np.radians(cfg["press"]["observe_pose_deg"])
        r.move_joints(q, speed=np.radians(20))
        print("Phase 1: jog joints to the observe pose")
        keys = {"1": (0, 1), "q": (0, -1), "2": (1, 1), "w": (1, -1), "3": (2, 1), "e": (2, -1)}
        shift = {"!": "1", "Q": "q", "@": "2", "W": "w", "#": "3", "E": "e"}
        while True:
            print(f"\r  joints {np.degrees(q).round(1)}  tag visible: "
                  f"{pc.loc.detect(r.frame(), *r.intrinsics()) is not None}   ", end="", flush=True)
            k = getch()
            if k in "\r\n": break
            step = 0.5 if k in shift else 2.0
            k = shift.get(k, k)
            if k in keys:
                i, s = keys[k]; q[i] += np.radians(s * step); q = r.clamp(q); r.command(q)
        cfg["press"]["observe_pose_deg"] = np.degrees(q).round(1).tolist()
        T = pc.locate_marker()
        print(f"\n  tag at {np.round(T[:3,3]*1000,1)} mm (robot frame)")

        print("Phase 2: jog the finger tip onto the lever end (lever UP)")
        p = r.tool() + [0, 0, 0.02]
        r.move_joints(K.ik(p), speed=np.radians(20))
        moves = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "r": (2, 1), "f": (2, -1)}
        while True:
            print(f"\r  finger at {np.round(p*1000,1)} mm   ", end="", flush=True)
            k = getch()
            if k in "\r\n": break
            step = 0.0005 if k.isupper() else 0.002
            if k.lower() in moves:
                i, s = moves[k.lower()]
                p2 = p.copy(); p2[i] += s * step
                try:
                    r.command(K.ik(p2)); p = p2
                except ValueError as e:
                    print(f"\n  {e}")
        pc.teach_from_tool(T)
        r.move_joints(K.ik(p + [0, 0, 0.03]))
        pc.observe()
        config.save(cfg); print("\nsaved", config.PATH, "- try it: python scripts/press_now.py")
    finally:
        r.close()

if __name__ == "__main__":
    main()

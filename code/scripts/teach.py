"""Step 3: teach places relative to their printed ArUco tags (so a nudged tray or cooker is
still found). Also used to set the survey and observe poses.

    python scripts/teach.py tray            # beak hovering just above the middle of the tray
    python scripts/teach.py cooker          # beak open, upper bill resting ON the COOK lever (lever up/off)
    python scripts/teach.py survey          # pose where the camera sees the whole work area

How: the servos go limp (except the gripper). Move the arm by hand - bus servos read their
real position, so Evin knows where you put it - press Enter. For tray/cooker it first asks you
to pose the arm where the camera can see the tag.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evin import config, kinematics as K
from evin.robot import RealRobot, JOINTS
from evin.skills import Skills

def limp(r, keep_gripper=True):
    for j in JOINTS[:-1] if keep_gripper else JOINTS:
        r.bus.torque(r.cfg[j]["id"], False)

def stiff(r):
    for j in JOINTS:
        r.bus.torque(r.cfg[j]["id"], True)
    r.command(r.read_joints())

def main(what):
    cfg = config.load()
    r = RealRobot(cfg)
    sk = Skills(r, cfg)
    try:
        if what == "survey":
            limp(r); input("Pose the arm so the camera sees your whole work area, press Enter...")
            cfg["skills"]["survey_pose_deg"] = np.degrees(r.read_joints()).round(1).tolist()
        elif what in cfg["targets"] or what in cfg["switches"]:
            item = cfg["targets"].get(what) or cfg["switches"][what]
            limp(r); input(f"Pose the arm so the camera sees the '{what}' tag (id {item['tag']}), press Enter...")
            stiff(r)
            if what in cfg["switches"]:
                item["observe_pose_deg"] = np.degrees(r.read_joints()).round(1).tolist()
            T = sk.locate_tag(item["tag"])
            print(f"  tag found at {np.round(T[:3, 3]*1000, 1)} mm")
            r.gripper(cfg["switches"][what].get("gripper", 1.0) if what in cfg["switches"] else 0.6)
            limp(r)
            input("Now place the beak " + ("ON the switch (unpressed)" if what in cfg["switches"] else "just above the drop spot") + ", press Enter...")
            q = r.read_joints()
            item["offset"] = (np.linalg.inv(T) @ np.append(K.tcp(q, K.PRESS if what in cfg["switches"] else None), 1))[:3].round(5).tolist()
            if what in cfg["switches"]:
                item["pitch_deg"] = round(float(np.degrees(q[1] + q[2] + q[3])), 1)
            print(f"  saved offset {np.round(np.array(item['offset'])*1000, 1)} mm in the tag frame")
            stiff(r)
        else:
            sys.exit(f"unknown name '{what}'. Known: survey, {', '.join(list(cfg['targets']) + list(cfg['switches']))}")
        config.save(cfg); print("saved", config.PATH)
        r.home()
    finally:
        r.close()

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "survey")

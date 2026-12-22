"""Step 2: tell Evin where each joint's zero is - by hand, no jogging needed.

    python scripts/calibrate.py

The servos go limp. Pose the arm by hand in its ZERO pose and press Enter:
  base     arm pointing straight forward
  shoulder upper arm level (horizontal)
  elbow    forearm in line with the upper arm
  wrist    head in line with the forearm (face looking straight ahead)
  twist    (wrist_roll) head upright, eye above the bill
  gripper  bill just closed
Then, for each joint, lift/turn it a little by hand in the + direction when asked
(+ = up for the pitch joints, left/anticlockwise from above for the base, clockwise as Evin sees it
for the twist, so its left cheek goes up, and open for the bill)
so the script learns each servo's direction. Encoders are absolute, so this survives reboots.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evin import config
from evin.sts import STSBus
from evin.robot import JOINTS

cfg = config.load(); s = cfg["servos"]
bus = STSBus(s["port"], s["baud"])
try:
    for j in JOINTS:
        bus.torque(s[j]["id"], False)
    input("Servos are limp. Hold the arm in its ZERO pose and press Enter...")
    for j in JOINTS:
        s[j]["zero"] = bus.position(s[j]["id"])
    print("zero counts:", {j: s[j]["zero"] for j in JOINTS})
    for j in JOINTS:
        input(f"Move the {j} joint a little in its + direction and hold it, then press Enter...")
        d = (bus.position(s[j]["id"]) - s[j]["zero"] + 2048) % 4096 - 2048
        if abs(d) < 30:
            print("  hardly moved - keeping the previous sign"); continue
        s[j]["sign"] = 1 if d > 0 else -1
        print(f"  {j}: moved {d} counts -> sign {s[j]['sign']:+d}")
    config.save(cfg)
    print("saved", config.PATH, "- the arm is still limp; run_evin.py will power it up gently")
finally:
    bus.close()

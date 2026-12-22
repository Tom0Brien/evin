"""Step 1: give each STS3215 its own bus ID (they all ship as ID 1).

    python scripts/setup_servos.py            # follow the prompts

Connect ONE servo at a time to the bus adapter (12 V on, USB to the Pi). The script finds it,
renames it and centres it (position 2048) so you can fit the horn mid-travel.
IDs: 1 base, 2 shoulder, 3 elbow, 4 wrist, 5 head twist (wrist_roll), 6 bill (gripper).
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evin import config
from evin.sts import STSBus, GOAL_POS
from evin.robot import JOINTS

cfg = config.load()
bus = STSBus(cfg["servos"]["port"], cfg["servos"]["baud"])
try:
    for j in JOINTS:
        want = cfg["servos"][j]["id"]
        input(f"\nConnect ONLY the {j} servo, then press Enter...")
        found = [i for i in range(1, 21) if bus.ping(i)]
        if len(found) != 1:
            print(f"  expected exactly one servo, found {found or 'none'} - skipping"); continue
        if found[0] != want:
            bus.change_id(found[0], want)
            print(f"  ID {found[0]} -> {want}")
        bus.torque(want, True)
        bus.write16(want, GOAL_POS, 2048)
        time.sleep(1.0)
        print(f"  {j} ready (id {want}), centred at 2048. Fit its horn now, with the joint mid-range.")
finally:
    bus.close()

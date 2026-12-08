"""Collect labelled photos for a watcher's state classifier (e.g. the rice cooker ON/OFF).

    python scripts/collect_data.py cooker                 # keys: o = ON, f = OFF, u = UNKNOWN, q = quit
    python scripts/collect_data.py cooker --every 10 --label on   # timelapse while a real cook runs

Evin goes to the watcher's observe pose and saves frames to data/<watcher>/<label>/.
Aim for 150+ per class over different times of day, lamp on/off, steam, the appliance nudged,
and for UNKNOWN: lid open, a hand in view, appliance missing. Then train on a PC:
    python scripts/train_classifier.py --data data/cooker --out models/cooker_state.onnx
"""
import argparse, os, sys, time
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evin import config
from evin.robot import RealRobot
from _keys import getch

ap = argparse.ArgumentParser()
ap.add_argument("watcher"); ap.add_argument("--every", type=float)
ap.add_argument("--label", choices=["on", "off", "unknown"])
ap.add_argument("--jitter", action="store_true", help="wiggle the pose a few degrees between shots")
a = ap.parse_args()
cfg = config.load(); w = cfg["watchers"][a.watcher]
r = RealRobot(cfg)
obs = np.radians(w["observe_pose_deg"])
r.move_joints(obs, speed=np.radians(30))

def save(label):
    if a.jitter:
        r.move_joints(obs + np.radians(np.r_[np.random.uniform(-3, 3, 4), 0]), settle=0.5)
    d = os.path.join("data", a.watcher, label); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{label}_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time()*1000)%1000:03d}.jpg")
    cv2.imwrite(p, r.frame(), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"saved {p}  ({len(os.listdir(d))} {label})")

try:
    if a.every:
        while True:
            save(a.label); time.sleep(a.every)
    while True:
        k = getch()
        if k == "q": break
        lab = {"o": "on", "f": "off", "u": "unknown"}.get(k)
        if lab: save(lab)
except KeyboardInterrupt:
    pass
finally:
    r.close()

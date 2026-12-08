"""Step 4: collect labelled photos of YOUR cooker for the ON/OFF classifier.

    python scripts/collect_data.py            # keys: o = save as ON, f = save as OFF,
                                              #       u = save as UNKNOWN (lid open, hand in view,
                                              #           lights off, cooker missing...), q = quit
    python scripts/collect_data.py --every 5 --label on    # timelapse while a real cook runs

Aim for 150+ images per class across mornings/evenings/lamp on/off, the lever both ways,
steam, reflections and with the cooker nudged around. Then copy data/ to a PC and run
train_classifier.py. Images are saved rotated upright, exactly as the classifier sees them.
"""
import argparse, os, sys, time
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ricebot import config
from ricebot.robot import RealRobot
from ricebot.camera import rotate
from calibrate_servos import getch

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data"); ap.add_argument("--every", type=float)
ap.add_argument("--label", choices=["on", "off", "unknown"]); ap.add_argument("--jitter", action="store_true",
                help="wiggle the observe pose a few degrees between shots (more robust model)")
a = ap.parse_args()
cfg = config.load(); r = RealRobot(cfg)
obs = np.radians(cfg["press"]["observe_pose_deg"])
r.move_joints(obs, speed=np.radians(20))

def save(label):
    if a.jitter:
        r.move_joints(obs + np.radians(np.random.uniform(-3, 3, 3)), settle=0.5)
    img = rotate(r.frame(), cfg["camera"]["rotate_display"])
    d = os.path.join(a.out, label); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{label}_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time()*1000)%1000:03d}.jpg")
    cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    n = len(os.listdir(d)); print(f"saved {p}  ({n} {label})")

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

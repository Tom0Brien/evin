"""Render a labelled ON/OFF/UNKNOWN dataset of the rice cooker from Evin's head camera
(randomised observe pose, cooker position/yaw, lighting, body colour, occluders). Good for testing
the training pipeline and pre-training; NOT a substitute for photos of your own cooker.

    MUJOCO_GL=egl python make_sim_dataset.py --n 150 --out ../code/data_sim/cooker
    python ../code/scripts/train_classifier.py --data ../code/data_sim/cooker --epochs 5
"""
import argparse, os, sys
import cv2
import numpy as np
import mujoco
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code"))
from sim_robot import SimRobot            # noqa: E402
from evin.config import DEFAULTS          # noqa: E402
import build_scene as S                   # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=150); ap.add_argument("--out", default="data_sim/cooker")
a = ap.parse_args()
rng = np.random.default_rng(0)
sim = SimRobot()
m = sim.m
observe = np.radians(DEFAULTS["watchers"]["cooker"]["observe_pose_deg"])
body_geom = next(i for i in range(m.ngeom) if m.geom_bodyid[i] == m.body("cooker").id and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CYLINDER)
rgba0 = m.geom_rgba[body_geom].copy()
for lab in ("off", "on", "unknown"):
    os.makedirs(os.path.join(a.out, lab), exist_ok=True)

for i in range(a.n * 3):
    lab = ("off", "on", "unknown")[i % 3]
    mujoco.mj_resetDataKeyframe(m, sim.d, 0)
    sim.move_cooker(*rng.uniform([-0.015, -0.015, -6], [0.015, 0.015, 6]))
    if lab == "unknown" and rng.random() < 0.4:
        sim.move_cooker(0.5, 0.4, 0)                 # cooker not there
    sim.on = lab == "on" if lab != "unknown" else bool(rng.random() < 0.5)
    sim._lights()
    sim.d.qpos[sim.lever_adr] = S.LEVER_DOWN if sim.on else S.LEVER_UP
    q = observe + np.append(rng.normal(0, 0.035, 4), 0)
    sim.d.qpos[sim.qadr] = q
    m.light_diffuse[:] = rng.uniform(0.35, 1.0)
    m.geom_rgba[body_geom][:3] = np.clip(rgba0[:3] * rng.uniform(0.75, 1.05, 3), 0, 1)
    mujoco.mj_forward(m, sim.d)
    img = sim.frame()
    if lab == "unknown" and rng.random() < 0.7:      # hand / lid / steam in the way
        x, y = rng.integers(0, 380, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + 260, int(y) + 300), tuple(int(c) for c in rng.integers(60, 220, 3)), -1)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(a.out, lab, f"{lab}_{i:05d}.jpg"), img)
print("done", a.n * 3, "images in", a.out)

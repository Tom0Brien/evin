"""Render a labelled ON/OFF/UNKNOWN dataset from the simulation (randomised pose, cooker
position, light, colours). Useful to test the training pipeline and to pre-train before
fine-tuning on real photos - it is NOT a substitute for photos of your own cooker.

    MUJOCO_GL=egl python make_sim_dataset.py --n 150 --out ../code/data_sim
"""
import argparse, os
import cv2
import numpy as np
import mujoco
from sim_robot import SimRobot
import build_scene as S

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=150); ap.add_argument("--out", default="data_sim")
a = ap.parse_args()
rng = np.random.default_rng(0)
sim = SimRobot()
m = sim.m
base = {b: m.body(b).pos.copy() for b in ("cooker", "lever", "aruco_tag")}
gbase = {g: m.geom(g).pos.copy() for g in ("light_cook", "light_warm")}
quat0 = {b: m.body(b).quat.copy() for b in base}
for lab in ("off", "on", "unknown"):
    os.makedirs(os.path.join(a.out, lab), exist_ok=True)

for i in range(a.n * 3):
    lab = ("off", "on", "unknown")[i % 3]
    for b in base: m.body(b).pos[:] = base[b]; m.body(b).quat[:] = quat0[b]
    for g in gbase: m.geom(g).pos[:] = gbase[g]
    sim.move_cooker(*rng.uniform([-0.015, -0.015, -6], [0.015, 0.015, 6]))
    if lab == "unknown" and rng.random() < 0.5:
        sim.move_cooker(0, 0.6, 0)                 # cooker gone
    sim.on = lab == "on"; sim._set_lights()
    sim.d.qpos[sim.lever_adr] = S.LEVER_DOWN if sim.on else S.LEVER_UP
    sim.d.qpos[:3] = np.radians([0, 120, -130]) + rng.normal(0, 0.04, 3)
    m.light_diffuse[:] = rng.uniform(0.3, 1.0)
    m.geom_rgba[m.geom("cooker_body").id][:3] = rng.uniform(0.6, 1.0, 3)
    mujoco.mj_forward(m, sim.d)
    img = cv2.rotate(sim.frame(), cv2.ROTATE_90_COUNTERCLOCKWISE)
    if lab == "unknown" and rng.random() < 0.6:     # hand / lid / steam occluding
        x, y = rng.integers(0, 300, 2); cv2.rectangle(img, (x, y), (x + 200, y + 260), tuple(int(c) for c in rng.integers(60, 200, 3)), -1)
    cv2.imwrite(os.path.join(a.out, lab, f"{lab}_{i:05d}.jpg"), img)
print("done", a.n * 3, "images in", a.out)

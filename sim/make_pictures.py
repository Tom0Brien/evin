"""Renders the README pictures from the simulation model.

    MUJOCO_GL=egl python make_pictures.py      # -> ../docs/evin.jpg, head_views.jpg, inside.jpg
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "docs")
BG = (226, 239, 247)
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "scene.xml")); d = mujoco.MjData(m)
m.vis.global_.offwidth, m.vis.global_.offheight = 2400, 1600
mujoco.mj_resetDataKeyframe(m, d, 0)
SOLID = m.geom_rgba.copy()
opt = mujoco.MjvOption(); opt.sitegroup[:] = 0

def shot(q, look, dist, az, el, w=1200, h=800, props=True, see_through=False):
    """q: joints in degrees; look: point (m) to look at, or 'head'."""
    d.qpos[:6] = np.radians(q); mujoco.mj_forward(m, d)
    if isinstance(look, str):
        b = m.body("head_link").id; look = d.xpos[b] + d.xmat[b].reshape(3, 3) @ [0.085, 0, 0.006]
    m.geom_rgba[:] = SOLID
    for g in range(m.ngeom):
        if see_through and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 1 \
                and m.mesh(m.geom_dataid[g]).name.split("_")[-1] in ("white", "orange", "cheek"):
            m.geom_rgba[g, 3] = 0.22
    hidden = {}
    for g in range(m.ngeom):
        n = m.body(m.body_rootid[m.geom_bodyid[g]]).name
        if not props and (n.startswith(("cube", "tray", "cooker"))):
            hidden[g] = m.geom_rgba[g].copy(), m.geom_matid[g]; m.geom_rgba[g, 3] = 0; m.geom_matid[g] = -1
    with mujoco.Renderer(m, h * 2, w * 2) as r:
        cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance, cam.azimuth, cam.elevation = dist, az, el
        r.update_scene(d, cam, opt); img = r.render()[:, :, ::-1].copy()
    for g, (c, mat) in hidden.items():
        m.geom_rgba[g] = c; m.geom_matid[g] = mat
    img[img.sum(2) == 0] = BG
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

def label(img, text):
    cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.9, (58, 45, 43), 2, cv2.LINE_AA)
    return img

def save(name, img):
    cv2.imwrite(os.path.join(DOCS, name), img, [cv2.IMWRITE_JPEG_QUALITY, 90]); print("wrote", name, img.shape)

UP = [18, 116, -80, -48, 14, 14]
save("evin.jpg", shot(UP, [0.055, 0.02, 0.135], 0.66, 128, -13))
v = [("Front", 0, 0, 180, -2), ("Three-quarter", 0, 0, 142, -14), ("Drive side", 0, 0, 90, -2), ("Head tilted", 32, 0, 165, -6),
     ("Bill open", 0, 50, 142, -10), ("Cable side", 0, 0, 270, -4)]
tiles = [label(shot([0, 104, -80, -24, twist, bill], "head", 0.25, az, el, 600, 480, props=False), t) for t, twist, bill, az, el in v]
save("head_views.jpg", np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
save("inside.jpg", np.hstack([shot([0, 104, -80, -24, 0, 12], [0.05, 0, 0.135], 0.62, az, -8, 800, 800, props=False, see_through=True) for az in (90, 215)]))

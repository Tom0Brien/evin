"""
Builds sim/scene.xml: Evin (from robot/evin.urdf) + servo actuators + head camera, on a desk
with three cubes, a tray marked with an ArUco tag, and a rice cooker whose COOK lever latches.

    python build_urdf.py && python build_scene.py
    python -m mujoco.viewer --mjcf=scene.xml
The same scene.xml (plus robot/meshes and robot/*.png) is what the web app loads into
MuJoCo-WASM in the browser.
"""
import os, sys
import xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(HERE, "robot", "evin.urdf")
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from evin.config import DEFAULTS as CONFIG

CUBE = 0.024
# where each block lies, and how it is turned (deg)
CUBES = {"red": ((0.143, 0.046), 48, "0.93 0.33 0.33 1"), "yellow": ((0.098, 0.105), 10, "0.98 0.80 0.25 1"),
         "teal": ((0.150, -0.014), -30, "0.25 0.72 0.70 1")}
TRAY_POS, TRAY_YAW = (0.112, -0.112), -45.0     # tray centre on the desk; it is turned so one side faces the base
TRAY_HALF = 0.055                   # 110 mm tray: room for three blocks side by side
TRAY_TAG_X = TRAY_HALF + 0.040      # tag beyond its outer wall, far enough that the wall does not hide it
TRAY_TAG_ID = 1
COOKER_POS = (-0.0411, 0.4114)       # cooker centre; it is turned so its front faces the robot (lever ~275 mm from the base axis)
LEVER_UP, LEVER_DOWN, LATCH_AT = np.radians(18), np.radians(-12), np.radians(-8)
# Contact as hard as plastic on wood: a bill that squeezes a 12 g block must not sink into it (MuJoCo's default does, by
# millimetres, because it scales the stiffness with the lighter body's mass)
HARD = ("0.0021 1", "0.99 0.9999 0.0002")
TAG_SIZE = 0.030                    # black square of the printed tags (m)
COOKER_TAG_ID = 0

JOINTS = ("base_yaw", "shoulder_pitch", "elbow_pitch", "wrist_pitch", "wrist_roll", "gripper")
HOME = np.radians([0, 128, -98, -58, 0, 0])      # same as evin.robot.HOME_DEG

def tag_png(path, tag_id, px=240):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    cv2.imwrite(path, cv2.aruco.generateImageMarker(d, tag_id, px))

def yaw_quat(deg):
    a = np.radians(deg) / 2
    return f"{np.cos(a):.6f} 0 0 {np.sin(a):.6f}"

def in_tray(p, tray):
    """Is point p inside the tray centred at `tray`?"""
    a = np.radians(TRAY_YAW); d = np.asarray(p)[:2] - np.asarray(tray)[:2]
    return bool(np.all(np.abs([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]] @ d) < TRAY_HALF))

def sub(parent, tag, **kw):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in kw.items()})

def build(out="scene.xml"):
    m = mujoco.MjModel.from_xml_path(URDF)
    tmp = os.path.join(HERE, "robot", "_robot_mjcf.xml")
    mujoco.mj_saveLastXML(tmp, m)
    root = ET.parse(tmp).getroot()
    os.remove(tmp)
    root.set("model", "evin_desk")
    for i in (COOKER_TAG_ID, TRAY_TAG_ID):
        tag_png(os.path.join(HERE, "robot", f"tag{i}.png"), i)

    comp = root.find("compiler")
    comp.set("meshdir", "robot/meshes/"); comp.set("texturedir", "robot/")
    sub(root, "option", timestep="0.001", integrator="implicitfast", cone="elliptic", impratio="10")
    vis = sub(root, "visual")
    sub(vis, "global", offwidth="1280", offheight="960")
    sub(vis, "headlight", ambient="0.35 0.35 0.35", diffuse="0.35 0.35 0.35", specular="0 0 0")
    sub(vis, "quality", shadowsize="4096")

    asset = root.find("asset")
    for i in (COOKER_TAG_ID, TRAY_TAG_ID):
        sub(asset, "texture", name=f"tag{i}", type="2d", file=f"tag{i}.png")
        sub(asset, "material", name=f"tag{i}", texture=f"tag{i}")
    sub(asset, "texture", name="desk", type="2d", builtin="checker", width=256, height=256,
        rgb1="0.86 0.80 0.72", rgb2="0.82 0.76 0.68")
    sub(asset, "material", name="desk", texture="desk", texrepeat="10 10", reflectance="0")

    wb = root.find("worldbody")
    names = {b.get("name"): b for b in wb.iter("body")}
    # robot: collide with the world but not itself; the gripper jaws get grippy friction
    for b in wb.iter("body"):
        for g in b.findall("geom"):
            visual = g.get("contype") == "0" and g.get("conaffinity") == "0"
            if visual:
                g.set("group", "1")
                continue
            # collision geom: invisible, collides with the world but not with the robot itself
            g.set("contype", "2"); g.set("conaffinity", "0"); g.set("group", "3"); g.set("rgba", "0.5 0.5 0.5 0")
            if b.get("name") in ("jaw_link", "head_link") and g.get("type") == "box":
                g.set("friction", "0.8 0.005 0.0005"); g.set("condim", "4"); g.set("priority", "1")
                g.set("solref", HARD[0]); g.set("solimp", HARD[1])
    for j in wb.iter("joint"):
        j.set("armature", "0.01")      # 345:1 gearbox -> large reflected rotor inertia
    wb.insert(0, ET.Element("geom", name="desk", type="plane", size="1 1 0.01", material="desk", contype="1", conaffinity="3"))
    wb.insert(0, ET.Element("light", pos="0.3 -0.3 0.9", dir="-0.25 0.3 -1", diffuse="0.45 0.45 0.45", specular="0.1 0.1 0.1", castshadow="true"))
    sub(wb, "camera", name="overview", pos="0.15 0.55 0.40", xyaxes="-0.97 0.24 0 -0.14 -0.56 0.82")
    sub(names["camera_link"], "camera", name="head", xyaxes="0 -1 0 0 0 1", fovy="49.4")
    sub(names["tcp_link"], "site", name="tcp", size="0.003", rgba="1 0.3 0.3 0.6")

    # ---- cubes
    for n, ((x, y), yaw, rgba) in CUBES.items():
        b = sub(wb, "body", name=f"cube_{n}", pos=f"{x} {y} {CUBE/2}", quat=yaw_quat(yaw))
        sub(b, "freejoint", name=f"cube_{n}")
        sub(b, "geom", type="box", size=f"{CUBE/2} {CUBE/2} {CUBE/2}", rgba=rgba, mass="0.012",
            friction="0.8 0.005 0.0005", condim="4", contype="1", conaffinity="3", solref=HARD[0], solimp=HARD[1])
    # ---- tray with a tag beside it
    tx, ty = TRAY_POS
    tray = sub(wb, "body", name="tray", pos=f"{tx} {ty} 0", quat=yaw_quat(TRAY_YAW))
    a = TRAY_HALF
    sub(tray, "geom", type="box", size=f"{a} {a} 0.002", pos="0 0 0.002", rgba="0.55 0.75 0.95 1", contype="1", conaffinity="3")
    for sx, sy, hx, hy in ((1, 0, 0.003, a), (-1, 0, 0.003, a), (0, 1, a, 0.003), (0, -1, a, 0.003)):
        sub(tray, "geom", type="box", size=f"{hx} {hy} 0.008", pos=f"{sx*a} {sy*a} 0.008", rgba="0.45 0.65 0.9 1",
            contype="1", conaffinity="3")
    sub(tray, "geom", name="tray_tag", type="box", size=f"{TAG_SIZE/2} {TAG_SIZE/2} 0.0004", pos=f"{TRAY_TAG_X} 0 0.0004",
        material=f"tag{TRAY_TAG_ID}", contype="0", conaffinity="0")
    sub(tray, "geom", type="box", size=f"{TAG_SIZE/2+0.006} {TAG_SIZE/2+0.006} 0.0003", pos=f"{TRAY_TAG_X} 0 0.0002",
        rgba="1 1 1 1", contype="0", conaffinity="0")
    # ---- rice cooker: body + lever (hinged) + lights + tag, all children so it moves as one
    cx, cy = COOKER_POS
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array([0, 0, 1.0]), np.arctan2(cy, cx))
    ck = sub(wb, "body", name="cooker", pos=f"{cx} {cy} 0", quat=" ".join(f"{v:.6f}" for v in q))
    # cooker frame: +x points AWAY from the robot, front face at x = -0.11
    sub(ck, "geom", type="cylinder", size="0.11 0.095", pos="0 0 0.095", rgba="0.97 0.96 0.93 1", contype="1", conaffinity="3")
    sub(ck, "geom", type="cylinder", size="0.105 0.02", pos="0 0 0.205", rgba="0.78 0.80 0.84 1", contype="1", conaffinity="3")
    sub(ck, "geom", type="box", size="0.004 0.06 0.05", pos="-0.106 0 0.10", rgba="0.18 0.19 0.23 1", contype="1", conaffinity="3")
    lv = sub(ck, "body", name="lever", pos="-0.113 0.02 0.085")
    sub(lv, "joint", name="lever_hinge", type="hinge", axis="0 1 0", range=f"{LEVER_DOWN:.4f} {LEVER_UP:.4f}",
        limited="true", stiffness="0.2", springref=f"{LEVER_UP:.4f}", damping="0.002")
    sub(lv, "geom", name="lever_geom", type="box", size="0.015 0.012 0.004", pos="-0.015 0 0", rgba="0.92 0.25 0.25 1",
        mass="0.01", contype="1", conaffinity="3")
    sub(lv, "site", name="lever_tip", pos="-0.026 0 0.004", size="0.003")
    sub(ck, "geom", name="light_cook", type="sphere", size="0.004", pos="-0.111 -0.025 0.115", rgba="0.3 0.05 0.05 1", contype="0", conaffinity="0")
    sub(ck, "geom", name="light_warm", type="sphere", size="0.004", pos="-0.111 -0.025 0.130", rgba="1 0.7 0.1 1", contype="0", conaffinity="0")
    tagb = sub(ck, "body", name="cooker_tag", pos="-0.1105 0.02 0.128", xyaxes="0 -1 0 0 0 1")
    sub(tagb, "geom", type="box", size=f"{TAG_SIZE/2+0.005} {TAG_SIZE/2+0.005} 0.0003", pos="0 0 -0.0004", rgba="1 1 1 1", contype="0", conaffinity="0")
    sub(tagb, "geom", name="cooker_tag_geom", type="box", size=f"{TAG_SIZE/2} {TAG_SIZE/2} 0.0005", material=f"tag{COOKER_TAG_ID}", contype="0", conaffinity="0")

    # ---- actuators: hobby servos = stiff position loops with a torque ceiling
    act = sub(root, "actuator")
    for j in JOINTS:
        grip = j == "gripper"
        lo, hi = m.jnt_range[m.joint(j).id]
        # STS3215: 2.94 N m stall, times the torque limit that code/evin/config.py sets for this joint
        top = 2.94 * CONFIG["servos"][j]["torque_limit"] / 1000
        sub(act, "position", name=j, joint=j, kp=12 if grip else 25, kv=0.25 if grip else 0.8,
            forcerange=f"{-top:.3f} {top:.3f}", forcelimited="true",
            ctrlrange=f"{lo:.4f} {hi:.4f}", ctrllimited="true")
    kf = sub(root, "keyframe")
    nq_robot = len(JOINTS)
    cube_q = " ".join(f"{x} {y} {CUBE/2} {yaw_quat(yaw)}" for (x, y), yaw, _ in CUBES.values())
    sub(kf, "key", name="home", qpos=" ".join(f"{v:.4f}" for v in HOME) + " " + cube_q + f" {LEVER_UP:.4f}",
        ctrl=" ".join(f"{v:.4f}" for v in HOME))
    ET.indent(root)
    path = os.path.join(HERE, out)
    ET.ElementTree(root).write(path)
    mm = mujoco.MjModel.from_xml_path(path)
    print(f"wrote {path}: nbody={mm.nbody} nq={mm.nq} nu={mm.nu} ncam={mm.ncam}")
    return path

if __name__ == "__main__":
    build()

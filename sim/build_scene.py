"""
Builds sim/scene.xml: the URDF robot + position-servo actuators + wrist camera
+ a rice cooker with a latching COOK lever, an indicator light and an ArUco tag.

    python build_urdf.py && python build_scene.py
    python -m mujoco.viewer --mjcf=scene.xml        # look at it (desktop)
"""
import os
import xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(HERE, "robot", "ricebot.urdf")

# ---- cooker layout (metres, world frame; robot base axis at origin, x forward)
COOKER_FRONT_X = 0.200      # front face of the cooker
TOOL_PLANE_Y = 0.037        # lateral plane the finger moves in when base yaw = 0
LEVER_PIVOT = (COOKER_FRONT_X, TOOL_PLANE_Y, 0.105)
LEVER_LEN = 0.030           # sticks out toward the robot
LEVER_UP = np.radians(18)   # rest angle (tip raised) = OFF / WARM
LEVER_DOWN = np.radians(-12)
LATCH_AT = np.radians(-8)   # pushing past this latches the cooker ON
MARKER_SIZE = 0.030         # printed ArUco side length (black square), metres
MARKER_ID = 0
MARKER_POS = (COOKER_FRONT_X - 0.0005, TOOL_PLANE_Y + 0.045, 0.150)

def make_marker_png(path, px=240):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    img = cv2.aruco.generateImageMarker(d, MARKER_ID, px)
    cv2.imwrite(path, img)

def build(out="scene.xml"):
    m = mujoco.MjModel.from_xml_path(URDF)
    tmp = os.path.join(HERE, "robot", "_robot_mjcf.xml")
    mujoco.mj_saveLastXML(tmp, m)
    root = ET.parse(tmp).getroot()
    root.set("model", "ricebot_scene")
    os.remove(tmp)
    make_marker_png(os.path.join(HERE, "robot", "aruco_0.png"))

    comp = root.find("compiler")
    comp.set("meshdir", "robot/meshes/")
    comp.set("texturedir", "robot/")
    ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth="1280", offheight="960")
    ET.SubElement(vis, "headlight", ambient="0.4 0.4 0.4", diffuse="0.6 0.6 0.6")

    asset = root.find("asset")
    ET.SubElement(asset, "texture", name="aruco", type="2d", file="aruco_0.png")
    ET.SubElement(asset, "material", name="aruco", texture="aruco", texuniform="false")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", width="256", height="256",
                  rgb1="0.82 0.78 0.72", rgb2="0.75 0.71 0.65")
    ET.SubElement(asset, "material", name="bench", texture="grid", texrepeat="8 8")

    # robot geoms: collide with world/cooker but not with each other
    wb = root.find("worldbody")
    for g in wb.iter("geom"):
        g.set("contype", "2"); g.set("conaffinity", "0")
    # floor, light
    wb.insert(0, ET.Element("geom", name="bench", type="plane", size="1 1 0.01", material="bench",
                            contype="1", conaffinity="3"))
    wb.insert(0, ET.Element("light", pos="0.3 -0.4 0.8", dir="-0.2 0.5 -1", diffuse="0.7 0.7 0.7"))
    ET.SubElement(wb, "camera", name="overview", pos="0.55 -0.55 0.45", xyaxes="0.7 0.7 0 -0.35 0.35 0.87")

    # wrist camera + finger contact sphere on the forearm
    fore = next(b for b in wb.iter("body") if b.get("name") == "forearm_link")
    tool = next(b for b in wb.iter("body") if b.get("name") == "tool_link")
    camb = next(b for b in wb.iter("body") if b.get("name") == "camera_link")
    ET.SubElement(camb, "camera", name="wrist", xyaxes="0 -1 0 0 0 1", fovy="50")
    ET.SubElement(tool, "geom", name="finger_tip", type="sphere", size="0.006", rgba="0.9 0.2 0.2 1",
                  contype="2", conaffinity="0", friction="0.8 0.005 0.0001")
    ET.SubElement(tool, "site", name="tool", size="0.003")

    # ---- rice cooker
    ck = ET.SubElement(wb, "body", name="cooker", pos=f"{COOKER_FRONT_X + 0.11} {TOOL_PLANE_Y + 0.03} 0")
    ET.SubElement(ck, "geom", name="cooker_body", type="cylinder", size="0.11 0.095", pos="0 0 0.095",
                  rgba="0.93 0.93 0.9 1", contype="1", conaffinity="3")
    ET.SubElement(ck, "geom", name="cooker_lid", type="cylinder", size="0.105 0.02", pos="0 0 0.205",
                  rgba="0.75 0.75 0.78 1", contype="1", conaffinity="3")
    # flat front panel so the lever and tag sit on a plane
    ET.SubElement(ck, "geom", name="panel", type="box", size="0.004 0.06 0.06", pos="-0.106 -0.03 0.11",
                  rgba="0.15 0.15 0.17 1", contype="1", conaffinity="3")
    px, py, pz = LEVER_PIVOT
    lever = ET.SubElement(wb, "body", name="lever", pos=f"{px - 0.003} {py} {pz}")
    ET.SubElement(lever, "joint", name="lever_hinge", type="hinge", axis="0 1 0",
                  range=f"{LEVER_DOWN:.4f} {LEVER_UP:.4f}", limited="true", stiffness="0.2",
                  springref=f"{LEVER_UP:.4f}", damping="0.002", ref="0")
    ET.SubElement(lever, "geom", name="lever_geom", type="box", size=f"{LEVER_LEN/2} 0.012 0.004",
                  pos=f"{-LEVER_LEN/2} 0 0", rgba="0.85 0.1 0.1 1", mass="0.01", contype="1", conaffinity="3")
    ET.SubElement(lever, "site", name="lever_tip", pos=f"{-LEVER_LEN + 0.004} 0 0.004", size="0.003")
    # indicator lights (rgba switched by the env: red=COOK, amber=WARM)
    ET.SubElement(wb, "geom", name="light_cook", type="sphere", size="0.004",
                  pos=f"{COOKER_FRONT_X - 0.002} {py - 0.03} {pz + 0.025}", rgba="0.3 0.05 0.05 1", contype="0", conaffinity="0")
    ET.SubElement(wb, "geom", name="light_warm", type="sphere", size="0.004",
                  pos=f"{COOKER_FRONT_X - 0.002} {py - 0.03} {pz + 0.040}", rgba="1 0.7 0.1 1", contype="0", conaffinity="0")
    # ArUco tag: thin box, textured face pointing -x (toward the robot)
    mx, my, mz = MARKER_POS
    full = MARKER_SIZE * 240 / 240  # generateImageMarker image = black square incl. 1-bit border
    tag = ET.SubElement(wb, "body", name="aruco_tag", pos=f"{mx} {my} {mz}", xyaxes="0 -1 0 0 0 1")
    ET.SubElement(tag, "geom", name="aruco_white", type="box", size=f"{full/2 + 0.006} {full/2 + 0.006} 0.0004",
                  pos="0 0 -0.0004", rgba="1 1 1 1", contype="0", conaffinity="0")
    ET.SubElement(tag, "geom", name="aruco_geom", type="box", size=f"{full/2} {full/2} 0.0005",
                  material="aruco", contype="0", conaffinity="0")

    # hobby servos: big reflected gear inertia + stiff position loop + limited torque
    for j in wb.iter("joint"):
        if j.get("name") in ("base_yaw", "shoulder_pitch", "elbow_pitch"):
            j.set("armature", "0.002")
    # ---- actuators
    act = ET.SubElement(root, "actuator")
    for j in ("base_yaw", "shoulder_pitch", "elbow_pitch"):
        ET.SubElement(act, "position", name=j, joint=j, kp="30", kv="0.5",
                      forcerange="-0.92 0.92", forcelimited="true", ctrlrange="-2.7 2.8", ctrllimited="true")
    sen = ET.SubElement(root, "sensor")
    ET.SubElement(sen, "jointpos", name="lever_angle", joint="lever_hinge")
    ET.SubElement(sen, "framepos", name="tool_pos", objtype="site", objname="tool")

    ET.indent(root)
    path = os.path.join(HERE, out)
    ET.ElementTree(root).write(path)
    mm = mujoco.MjModel.from_xml_path(path)   # validate
    print(f"wrote {path}: nbody={mm.nbody} nu={mm.nu} ncam={mm.ncam}")
    return path

if __name__ == "__main__":
    build()

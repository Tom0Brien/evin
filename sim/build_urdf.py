"""
Builds robot/evin.urdf (+ meshes) from the print files in stl/ and cad/assembly.json, and
code/evin/geometry.json with the constants the robot code and the web app's kinematics use.
The URDF loads directly in MuJoCo (mujoco.MjModel.from_xml_path) thanks to the
<mujoco><compiler/></mujoco> block, and works in ROS / PyBullet too.

    python build_urdf.py [--theme classic|black]

The design itself is in cad/design/ (see cad/README.md); assembly.json says where each part sits.
"""
import json, os
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
OUT = os.path.join(HERE, "robot")
MESH = os.path.join(OUT, "meshes")
os.makedirs(MESH, exist_ok=True)

ASSEMBLY = json.load(open(os.path.join(ROOT, "cad", "assembly.json")))
G = ASSEMBLY["geometry_mm"]
HINGE, GRIP_Z, TIP_X = G["hinge"], G["grip_z"], G["bill_tip_x"]

# head points, mm from the wrist, on the twist axis (x = the way the face looks, z = up)
TCP = (TIP_X - 10.0, 0.0, GRIP_Z - 18.0)       # centre of a 24 mm block: 6 mm under the upper bill (room for one turned
                                       # 45 deg), and deep enough that the bill's tip stays 3 mm off the desk
PRESS = (TIP_X - 0.5, 0.0, GRIP_Z + 1.5)
CAM = (G["lens"][0], 0.0, G["lens"][1])

LINKS = ("base_link", "turntable_link", "upper_arm_link", "forearm_link", "wrist_link", "head_link", "jaw_link")

# simple collision boxes where a convex hull would be wrong (head + bills): (centre, size, roll) in the link's frame
x0, x1, hy, z0, z1 = G["head"]
sx0, sx1, sy, sz = G["servo_housing"]
lx0, lx1, ltop, lbot, lhy = G["lower_bill"]
VEE_W, VEE_D = 4.5, 4.0                 # both bills have a groove: half width, depth

def bill_boxes(xa, xb, face, back, half_w):
    """A bill as boxes: flat shoulders beside the groove, and the groove's two sloping flanks."""
    up = np.sign(back - face); t = abs(back - face); L = xb - xa; xm = (xa + xb) / 2
    out = [((xm, s * (VEE_W + half_w) / 2, (face + back) / 2), (L, half_w - VEE_W, t), 0.0) for s in (-1, 1)]
    ang = np.arctan2(VEE_D, VEE_W); w = np.hypot(VEE_D, VEE_W); th = 3.0
    for s in (-1, 1):               # flank from (s * VEE_W, face) to (0, face + up * VEE_D), its solid side away from the mouth
        n = np.array([s * np.sin(ang), up * np.cos(ang)])
        c = np.array([s * VEE_W / 2, face + up * VEE_D / 2]) + n * th / 2
        out.append(((xm, c[0], c[1]), (L, w, th), -s * up * ang))
    return out

def rel(boxes, o):
    return [((c[0] - o[0], c[1], c[2] - o[1]), s, r) for c, s, r in boxes]

bx0, bx1, by0, by1, bz0, bz1 = G["wrist_box"]
PRIM = {
    "wrist_link": [(((bx0 + bx1) / 2, (by0 + by1) / 2, (bz0 + bz1) / 2), (bx1 - bx0, by1 - by0, bz1 - bz0), 0.0)],
    "head_link": [(((x0 + x1) / 2, 0, (z0 + z1) / 2), (x1 - x0, 2 * hy, z1 - z0), 0.0),
                  (((sx0 + sx1) / 2, 0, (sz + z0) / 2), (sx1 - sx0, 2 * sy, z0 - sz), 0.0)]
                 + bill_boxes(x1 - 3.5, TIP_X, GRIP_Z, G["bill_top_z"], G["bill_half_w"] - 1),
    "jaw_link": rel(bill_boxes(TIP_X - 22, lx1, ltop, lbot, G["bill_half_w"] + 2), HINGE),
}

# collision-free ranges, checked by cad/verify.py (each joint swept with the real meshes and servos).
# gripper: 0 = bills shut, + = the lower bill drops open.
# wrist_roll: + turns the head clockwise as seen by Evin.
LIMITS = {"base_yaw": (-150, 150), "shoulder_pitch": (-15, 195), "elbow_pitch": (-105, 105),
          "wrist_pitch": (-105, 60), "wrist_roll": (-90, 90), "gripper": (0, 60)}

# colour schemes: the print files are the same, only the filament (and so the sim/twin look) differs
_COMMON = {"dark": "0.10 0.10 0.12", "horn": "0.74 0.76 0.80", "steel": "0.62 0.64 0.68", "rubber": "0.25 0.25 0.27"}
THEMES = {
    "classic": {"white": "0.965 0.953 0.925", "orange": "1.0 0.54 0.18", "cheek": "1.0 0.62 0.36", "black": "0.11 0.125 0.15", **_COMMON},
    "black": {"white": "0.17 0.17 0.18", "orange": "0.17 0.17 0.18", "cheek": "0.17 0.17 0.18", "black": "0.17 0.17 0.18", **_COMMON},
}
THEME_FILE = os.path.join(OUT, "theme.txt")

def f(v):
    return " ".join(f"{x:.6g}" for x in v)

def load_parts():
    """[(part, link, colour, mesh in its link's frame in mm, grams)]"""
    out = []
    for p in ASSEMBLY["parts"]:
        m = trimesh.load(os.path.join(ROOT, p["file"]), process=True)
        m.apply_transform(np.vstack([p["to_link"], [0, 0, 0, 1]]))
        out.append((p["part"], p["link"], p["colour"], m, p["grams"]))
    return out

def inertial(parts):
    """Mass (kg), centre (m) and inertia (kg m^2) of a link: every part spreads its real weight over its shape."""
    items = []
    for _, _, _, m, grams in parts:
        m = m.copy(); m.density = grams / abs(m.volume)
        items.append((grams, np.array(m.center_mass), np.array(m.moment_inertia)))
    M = sum(i[0] for i in items)
    com = sum(i[0] * i[1] for i in items) / M
    I = np.zeros((3, 3))
    for m, c, Ic in items:
        d = c - com
        I += Ic + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return M / 1000, com / 1000, I * 1e-9

def link_xml(name, parts):
    M, com, I = inertial(parts)
    x = ""
    # one visual mesh per colour (fewer files for the web twin), one collision mesh per big printed part
    for col in dict.fromkeys(p[2] for p in parts):
        stl = f"{name[:-5]}_{col}.stl"
        trimesh.util.concatenate([p[3] for p in parts if p[2] == col]).export(os.path.join(MESH, stl))
        x += f'\n    <visual><geometry><mesh filename="{stl}" scale="0.001 0.001 0.001"/></geometry><material name="{col}"/></visual>'
    if name in PRIM:
        for c, s, roll in PRIM[name]:
            x += f'\n    <collision><origin xyz="{f(np.array(c)/1000)}" rpy="{roll:.5f} 0 0"/><geometry><box size="{f(np.array(s)/1000)}"/></geometry></collision>'
    else:
        for part, _, col, m, grams in parts:
            if col == "white" and grams > 5:
                stl = f"hull_{part}.stl"
                m.convex_hull.export(os.path.join(MESH, stl))
                x += f'\n    <collision><geometry><mesh filename="{stl}" scale="0.001 0.001 0.001"/></geometry></collision>'
    return f"""
  <link name="{name}">
    <inertial><origin xyz="{f(com)}"/><mass value="{M:.5f}"/>
      <inertia ixx="{I[0,0]:.4e}" ixy="{I[0,1]:.4e}" ixz="{I[0,2]:.4e}" iyy="{I[1,1]:.4e}" iyz="{I[1,2]:.4e}" izz="{I[2,2]:.4e}"/></inertial>{x}
  </link>"""

def joint_xml(name, parent, child, xyz, axis, lo, hi):
    # STS3215 12 V: 30 kg.cm stall (2.9 N m), 10 kg.cm rated (0.98 N m), ~4.7 rad/s no load
    return f"""
  <joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/>
    <origin xyz="{f(np.array(xyz)/1000)}"/><axis xyz="{f(axis)}"/>
    <limit lower="{lo:.4f}" upper="{hi:.4f}" effort="2.9" velocity="4.7"/><dynamics damping="0.1" friction="0.03"/>
  </joint>"""

def fixed_xml(name, parent, xyz):
    return f"""
  <link name="{name}"/>
  <joint name="{name}_fixed" type="fixed"><parent link="{parent}"/><child link="{name}"/><origin xyz="{f(np.array(xyz)/1000)}"/></joint>"""

def build(theme=None):
    theme = theme or (open(THEME_FILE).read().strip() if os.path.exists(THEME_FILE) else "classic")
    materials = "\n".join(f'  <material name="{k}"><color rgba="{v} 1"/></material>' for k, v in THEMES[theme].items())
    for old in os.listdir(MESH):
        os.remove(os.path.join(MESH, old))
    parts = load_parts()
    body = "".join(link_xml(n, [p for p in parts if p[1] == n]) for n in LINKS)
    L = {k: tuple(np.radians(v)) for k, v in LIMITS.items()}
    up = (0, -1, 0)                          # + raises, for every pitch joint
    joints = (joint_xml("base_yaw", "base_link", "turntable_link", (0, 0, G["base_z"]), (0, 0, 1), *L["base_yaw"])
              + joint_xml("shoulder_pitch", "turntable_link", "upper_arm_link", (0, 0, G["shoulder_z"]), up, *L["shoulder_pitch"])
              + joint_xml("elbow_pitch", "upper_arm_link", "forearm_link", (G["neck"], 0, 0), up, *L["elbow_pitch"])
              + joint_xml("wrist_pitch", "forearm_link", "wrist_link", (G["forearm"], 0, 0), up, *L["wrist_pitch"])
              + joint_xml("wrist_roll", "wrist_link", "head_link", (0, 0, G["twist_z"]), (1, 0, 0), *L["wrist_roll"])
              + joint_xml("gripper", "head_link", "jaw_link", (HINGE[0], 0, HINGE[1]), (0, 1, 0), *L["gripper"]))
    fixed = fixed_xml("tcp_link", "head_link", TCP) + fixed_xml("camera_link", "head_link", CAM)
    path = os.path.join(OUT, "evin.urdf")
    open(path, "w").write(f"""<?xml version="1.0"?>
<!-- Evin: cute 5-DOF desk arm + duck-bill gripper, 6 x Feetech STS3215. Generated by sim/build_urdf.py -->
<robot name="evin">
  <mujoco><compiler meshdir="meshes/" balanceinertia="true" discardvisual="false" fusestatic="false" strippath="false"/></mujoco>
{materials}
{body}{joints}{fixed}
</robot>
""")
    geom = {"units": "m", "joints": list(LIMITS), "limits_deg": LIMITS,
            "BASE_Z": G["base_z"] / 1000, "SH_Z": G["shoulder_z"] / 1000, "L1": G["neck"] / 1000, "L2": G["forearm"] / 1000, "TWIST_Z": G["twist_z"] / 1000,
            "TCP": [v / 1000 for v in TCP], "PRESS": [v / 1000 for v in PRESS], "CAM": [v / 1000 for v in CAM],
            "GRIP_CLOSED_RAD": 0.0, "GRIP_OPEN_RAD": float(np.radians(55))}
    gp = os.path.join(ROOT, "code", "evin", "geometry.json")
    json.dump(geom, open(gp, "w"), indent=2)
    print("wrote", path, "and", gp, f"| {sum(p[4] for p in parts):.0f} g, shoulder {G['base_z'] + G['shoulder_z']:.1f} mm above the desk")
    return path

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme", choices=sorted(THEMES), help="colour scheme (remembered in sim/robot/theme.txt)")
    a = ap.parse_args()
    if a.theme:
        open(THEME_FILE, "w").write(a.theme + "\n")
    build(a.theme)

"""
Builds robot/evin.urdf (+ meshes) from cad/arm_cad.py, and code/evin/geometry.json with the
constants the robot code and the web app's in-browser kinematics use.
The URDF loads directly in MuJoCo (mujoco.MjModel.from_xml_path) thanks to the
<mujoco><compiler/></mujoco> block, and works in ROS / PyBullet too.

    python build_urdf.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cad"))
import arm_cad as C  # noqa: E402

OUT = os.path.join(HERE, "robot")
MESH = os.path.join(OUT, "meshes")
os.makedirs(MESH, exist_ok=True)

PLA = 0.45e-3          # g/mm^3: chunky parts printed with 3 walls + 15 % gyroid infill
SERVO_G = 55.0         # STS3215
STEEL_BULK = 4.3e-3   # g/mm^3: steel shot or stacked washers fill ~55 % of a pocket (solid steel is 7.85e-3)
BALLAST_G = round(C.foot_pockets().volume() * STEEL_BULK, -1)    # steel set into the foot

GX, GZ = C.GRIP_AX
TCP = (93.0, 0.0, C.BEAK_Z - 18.0)                 # centre of a 24 mm block in front of the face; 6 mm under the bill (room for a cube turned 45 deg)
CAM = (C.HEAD_X1 + 1.0, 0.0, C.CAM_Z)

def servo_box_link(L):      # servo body in a link frame (axis at x = L, body toward -x)
    return ((L - (C.S_L / 2 - C.S_OFF), 0.0, 0.0), (C.S_L, C.S_H, C.S_W), SERVO_G)

BOXES = {
    "base_link": [((-(C.S_L / 2 - C.S_OFF), 0, C.FOOT_T + C.BASE_FACE - C.S_H / 2), (C.S_L, C.S_W, C.S_H), SERVO_G),
                  ((0, 0, C.BALLAST_D / 2), (2 * C.BALLAST_R1, 2 * C.BALLAST_R1, C.BALLAST_D), BALLAST_G),        # steel in the foot
                  ((C.ADAPTER[0], 0, C.FOOT_T + 6), (33, 42, 10), 16.0)],             # bus adapter
    "turntable_link": [((0, 0, C.SH_Z - (C.S_L / 2 - C.S_OFF)), (C.S_W, C.S_H, C.S_L), SERVO_G)],
    "upper_arm_link": [servo_box_link(C.L1)],
    "forearm_link": [servo_box_link(C.L2)],
    "head_link": [((GX, 0, GZ + (C.S_L / 2 - C.S_OFF)), (C.S_W, C.S_H, C.S_L), SERVO_G),
                  ((C.CAM_BOARD_X - 3, 0, C.CAM_Z), (5, 32, 32), 20.0)],
    "jaw_link": [],
}
def vee_boxes(xc, lx, z_face, z_back, gx, gz):
    """A grip plate with its 90-degree groove, as boxes: two shoulders + a thinner middle."""
    t, v = z_back - z_face, C.VEE * np.sign(z_back - z_face)
    w = C.BILL_Y - 1 - C.VEE
    return [((xc - gx, sy * (C.VEE + w / 2), (z_face + z_back) / 2 - gz), (lx, w, abs(t))) for sy in (-1, 1)] + \
           [((xc - gx, 0, (z_face + v + z_back) / 2 - gz), (lx, 2 * C.VEE, abs(t) - C.VEE))]

# simple collision primitives where a convex hull would be wrong (head + beak + jaw).
# (A finer stack of boxes with the vee grooves held slightly better in a pure grasp test but
#  broke the switch press and the tidy-up run, so the plain boxes stay.)
PRIM = {
    "head_link": [(((C.HEAD_X0 + C.HEAD_X1) / 2, 0, (C.HEAD_Z0 + C.HEAD_Z1) / 2), (C.HEAD_X1 - C.HEAD_X0, 2 * C.HEAD_Y, C.HEAD_Z1 - C.HEAD_Z0)),
                  (((C.HEAD_X1 + C.BEAK_X1) / 2, 0, (C.BEAK_Z + C.BILL_TOP) / 2), (C.BEAK_X1 - C.HEAD_X1, 2 * C.BILL_Y - 4, C.BILL_TOP - C.BEAK_Z))],
    "jaw_link": [(((GX + 20 + C.JAW_TIP_X) / 2 - GX, 0, C.BEAK_Z - C.JAW_T / 2 - GZ), (C.JAW_TIP_X - GX - 20, 2 * C.BILL_Y + 6, C.JAW_T))],
}

def f(v):
    return " ".join(f"{x:.6g}" for x in v)

def inertial(mesh, boxes):
    mesh.density = PLA
    parts = [(mesh.mass, mesh.center_mass, mesh.moment_inertia)]
    for c, s, m in boxes:
        sx, sy, sz = s
        parts.append((m, np.array(c, float), m / 12 * np.diag([sy**2 + sz**2, sx**2 + sz**2, sx**2 + sy**2])))
    M = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / M
    I = np.zeros((3, 3))
    for m, c, Ic in parts:
        d = c - com
        I += Ic + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return M / 1000, com / 1000, I * 1e-9

def link_xml(name, meshes):
    import trimesh
    printed = [m for _, m, col in meshes if col not in ("servo", "horn")]       # servo mass is in BOXES
    M, com, I = inertial(trimesh.util.concatenate(printed), BOXES[name])
    x = ""
    for stl, _, col in meshes:
        x += f'\n    <visual><geometry><mesh filename="{stl}" scale="0.001 0.001 0.001"/></geometry><material name="{col}"/></visual>'
        if name not in PRIM and col not in ("servo", "horn") and stl != "foot.stl":
            x += f'\n    <collision><geometry><mesh filename="{stl}" scale="0.001 0.001 0.001"/></geometry></collision>'
    if name == "base_link":         # the foot touches the desk only through its rubber bumpers
        for px, py in C.FOOT_PADS:
            x += f'\n    <collision><origin xyz="{f(np.array([px, py, -C.PAD_H / 2 + 0.6]) / 1000)}"/><geometry><box size="{f(np.array([10, 10, C.PAD_H + 1.2]) / 1000)}"/></geometry></collision>'
    for c, s in PRIM.get(name, []):
        x += f'\n    <collision><origin xyz="{f(np.array(c)/1000)}"/><geometry><box size="{f(np.array(s)/1000)}"/></geometry></collision>'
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

# collision-free ranges found by cad/verify.py (each joint swept with the real meshes, servos and horns)
LIMITS = {"base_yaw": (-150, 150), "shoulder_pitch": (-15, 165), "elbow_pitch": (-115, 115),
          "wrist_pitch": (-95, 90), "gripper": (-2, 60)}

# colour schemes: the parts and the STLs are the same, only the filament (and so the sim/twin look) differs
THEMES = {
    "classic": {"cream": "0.97 0.93 0.86", "coral": "0.97 0.52 0.43", "white": "0.99 0.99 0.98",
                "eye": "0.17 0.18 0.23", "servo": "0.07 0.07 0.08", "horn": "0.72 0.74 0.78"},
    # everything printed in one black PLA; the servos are black anyway, the horns stay silver
    "black": {"cream": "0.17 0.17 0.18", "coral": "0.17 0.17 0.18", "white": "0.17 0.17 0.18",
              "eye": "0.17 0.17 0.18", "servo": "0.07 0.07 0.08", "horn": "0.72 0.74 0.78"},
}
THEME_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot", "theme.txt")

def build(theme=None):
    theme = theme or (open(THEME_FILE).read().strip() if os.path.exists(THEME_FILE) else "classic")
    materials = "\n".join(f'  <material name="{k}"><color rgba="{v} 1"/></material>' for k, v in THEMES[theme].items())
    raw = {}
    for name, (fn, _, col) in C.PARTS.items():
        if name in ("fit_test", "cable_drum"):
            continue
        m = C.to_trimesh(fn())
        m.export(os.path.join(MESH, f"{name}.stl"))
        raw[name] = (f"{name}.stl", m, col)
    for old in os.listdir(MESH):
        if old[:-4] not in raw:
            os.remove(os.path.join(MESH, old))
    raw["base"][1].apply_translation([0, 0, C.FOOT_T])
    raw["base"][1].export(os.path.join(MESH, "base.stl"))
    def extra(name, man, col):
        m = C.to_trimesh(man)
        m.export(os.path.join(MESH, f"{name}.stl"))
        return (f"{name}.stl", m, col)
    drum = extra("cable_drum", C.drum_on_plate(C.make_cable_drum()), "white")
    case, horn = C.servo_model()
    sv = {
        "base": (case.translate([0, 0, C.BASE_FACE + C.FOOT_T]), horn.translate([0, 0, C.BASE_FACE + C.FOOT_T])),
        "shoulder": (C.to_tower(case, C.SH_Z), C.to_tower(horn, C.SH_Z)),
        "elbow": (C.to_link(case, C.L1), C.to_link(horn, C.L1)),
        "wrist": (C.to_link(case, C.L2), C.to_link(horn, C.L2)),
        "grip": (C.to_chin(case), C.to_chin(horn)),
    }
    # the horn turns with the output shaft, so it belongs to the child link (moved into that link's frame)
    child_origin = {"base": (0, 0, C.FOOT_T + C.TT_UNDER), "shoulder": (0, 0, C.SH_Z), "elbow": (C.L1, 0, 0),
                    "wrist": (C.L2, 0, 0), "grip": (GX, 0, GZ)}
    servos = {k: [extra(f"servo_{k}", c, "servo")] for k, (c, h) in sv.items()}
    horns = {k: [extra(f"horn_{k}", h.translate([-v for v in child_origin[k]]), "horn")] for k, (c, h) in sv.items()}
    links = {
        "base_link": [raw["foot"], raw["base"]] + servos["base"],
        "turntable_link": [raw["turntable"], raw["shoulder_lid"]] + servos["shoulder"] + horns["base"],
        "upper_arm_link": [raw["upper_arm"], raw["upper_plate"], raw["elbow_lid"], drum] + servos["elbow"] + horns["shoulder"],
        "forearm_link": [raw["forearm"], raw["fore_plate"], raw["wrist_lid"], drum] + servos["wrist"] + horns["elbow"],
        "head_link": [raw["head"], raw["head_plate"], raw["faceplate"], raw["bill"], drum] + servos["grip"] + horns["wrist"],
        "jaw_link": [raw["jaw"]] + horns["grip"],
    }
    body = "".join(link_xml(n, ms) for n, ms in links.items())
    r = np.radians
    L = {k: (r(a), r(b)) for k, (a, b) in LIMITS.items()}
    up = (0, -1, 0)                          # + raises, for every pitch joint
    joints = (joint_xml("base_yaw", "base_link", "turntable_link", (0, 0, C.FOOT_T + C.TT_UNDER), (0, 0, 1), *L["base_yaw"])
              + joint_xml("shoulder_pitch", "turntable_link", "upper_arm_link", (0, 0, C.SH_Z), up, *L["shoulder_pitch"])
              + joint_xml("elbow_pitch", "upper_arm_link", "forearm_link", (C.L1, 0, 0), up, *L["elbow_pitch"])
              + joint_xml("wrist_pitch", "forearm_link", "head_link", (C.L2, 0, 0), up, *L["wrist_pitch"])
              + joint_xml("gripper", "head_link", "jaw_link", (GX, 0, GZ), (0, 1, 0), *L["gripper"]))
    fixed = fixed_xml("tcp_link", "head_link", TCP) + fixed_xml("camera_link", "head_link", CAM)
    urdf = f"""<?xml version="1.0"?>
<!-- Evin v3: cute 4-DOF desk arm + beak gripper, 5 x Feetech STS3215. Generated by sim/build_urdf.py -->
<robot name="evin">
  <mujoco><compiler meshdir="meshes/" balanceinertia="true" discardvisual="false" fusestatic="false" strippath="false"/></mujoco>
{materials}
{body}{joints}{fixed}
</robot>
"""
    path = os.path.join(OUT, "evin.urdf")
    open(path, "w").write(urdf)
    geom = {"units": "m", "joints": list(LIMITS), "limits_deg": LIMITS,
            "BASE_Z": (C.FOOT_T + C.TT_UNDER) / 1000, "SH_Z": C.SH_Z / 1000, "L1": C.L1 / 1000, "L2": C.L2 / 1000,
            "TCP": [v / 1000 for v in TCP], "PRESS": [C.BEAK_X1 / 1000, 0.0, (C.BEAK_Z + 3.0) / 1000], "CAM": [v / 1000 for v in CAM],
            "GRIP_CLOSED_RAD": float(np.radians(-1)), "GRIP_OPEN_RAD": float(np.radians(55))}
    gp = os.path.normpath(os.path.join(HERE, "..", "code", "evin", "geometry.json"))
    json.dump(geom, open(gp, "w"), indent=2)
    print("wrote", path, "and", gp, f"| shoulder height {C.TT_UNDER + C.SH_Z:.1f} mm")
    return path

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme", choices=sorted(THEMES), help="colour scheme (remembered in sim/robot/theme.txt)")
    a = ap.parse_args()
    if a.theme:
        open(THEME_FILE, "w").write(a.theme + "\n")
    build(a.theme)

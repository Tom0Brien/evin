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

GX, GZ = C.GRIP_AX
TCP = (93.0, 0.0, C.BEAK_Z - 18.0)                 # centre of a 24 mm block in front of the face; 6 mm under the bill (room for a cube turned 45 deg)
CAM = (C.HEAD_X1 + 1.0, 0.0, C.CAM_Z)
FACE = (C.HEAD_X1 + C.FACE_PROUD, 0.0, C.OLED_Z)

def servo_box_link(L):      # servo body in a link frame (axis at x = L, body toward -x)
    return ((L - (C.S_L / 2 - C.S_OFF), 0.0, 0.0), (C.S_L, C.S_H, C.S_W), SERVO_G)

BOXES = {
    "base_link": [((-(C.S_L / 2 - C.S_OFF), 0, C.BASE_FACE - C.S_H / 2), (C.S_L, C.S_W, C.S_H), SERVO_G)],
    "turntable_link": [((0, 0, C.SH_Z - (C.S_L / 2 - C.S_OFF)), (C.S_W, C.S_H, C.S_L), SERVO_G)],
    "upper_arm_link": [servo_box_link(C.L1)],
    "forearm_link": [servo_box_link(C.L2)],
    "head_link": [((GX, 0, GZ + (C.S_L / 2 - C.S_OFF)), (C.S_W, C.S_H, C.S_L), SERVO_G),
                  ((C.CAM_BOARD_X - 3, 0, C.CAM_Z), (5, 32, 32), 20.0),
                  ((C.HEAD_X1 - 6, 0, C.OLED_Z), (4, 27, 28), 6.0)],
    "jaw_link": [],
}
def vee_boxes(xc, lx, z_face, z_back, gx, gz):
    """A grip plate with its 90-degree groove, as boxes: two shoulders + a thinner middle."""
    t, v = z_back - z_face, C.VEE * np.sign(z_back - z_face)
    w = C.BILL_Y - 1 - C.VEE
    return [((xc - gx, sy * (C.VEE + w / 2), (z_face + z_back) / 2 - gz), (lx, w, abs(t))) for sy in (-1, 1)] + \
           [((xc - gx, 0, (z_face + v + z_back) / 2 - gz), (lx, 2 * C.VEE, abs(t) - C.VEE))]

# simple collision primitives where a convex hull would be wrong (head + beak + jaw)
PRIM = {
    # the pebble as three stacked boxes (its rounded chin matters: blocks are held just in front of it)
    "head_link": [(((C.HEAD_X0 + C.HEAD_X1) / 2, 0, (C.BEAK_Z + C.HEAD_Z1) / 2), (C.HEAD_X1 - C.HEAD_X0, 2 * C.HEAD_Y, C.HEAD_Z1 - C.BEAK_Z)),
                  (((C.HEAD_X0 + C.HEAD_X1 - 3) / 2, 0, (C.BEAK_Z + C.HEAD_Z0 + 3) / 2), (C.HEAD_X1 - 3 - C.HEAD_X0, 2 * C.HEAD_Y - 6, C.BEAK_Z - C.HEAD_Z0 - 3)),
                  (((C.HEAD_X0 + C.HEAD_X1 - C.HEAD_R) / 2, 0, C.HEAD_Z0 + 1.5), (C.HEAD_X1 - C.HEAD_R - C.HEAD_X0, 2 * C.HEAD_Y - 10, 3)),
                  ] + vee_boxes((C.HEAD_X1 + C.BEAK_X1) / 2, C.BEAK_X1 - C.HEAD_X1, C.BEAK_Z, C.BILL_TOP, 0, 0),
    # jaw (frame = gripper axis): lip, riser in front of the chin, chin strap
    "jaw_link": vee_boxes((C.HEAD_X1 + C.JAW_TIP_X) / 2, C.JAW_TIP_X - C.HEAD_X1, C.BEAK_Z - 0.3, C.BEAK_Z - C.JAW_T, GX, GZ) + [
                 ((C.HEAD_X1 + 3.3 - GX, 0, (C.CHIN_Z + C.BEAK_Z) / 2 - GZ), (5.4, 2 * C.BILL_Y, C.BEAK_Z - C.CHIN_Z)),
                 (((GX + 21 + C.HEAD_X1 + 6) / 2 - GX, 0, (C.CHIN_Z + C.HEAD_Z0) / 2 - GZ), (C.HEAD_X1 + 6 - GX - 21, 2 * C.BILL_Y, C.HEAD_Z0 - C.CHIN_Z))],
}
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
    M, com, I = inertial(trimesh.util.concatenate([m for _, m, _ in meshes]), BOXES[name])
    x = ""
    for stl, _, col in meshes:
        x += f'\n    <visual><geometry><mesh filename="{stl}" scale="0.001 0.001 0.001"/></geometry><material name="{col}"/></visual>'
        if name not in PRIM:
            x += f'\n    <collision><geometry><mesh filename="{stl}" scale="0.001 0.001 0.001"/></geometry></collision>'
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

LIMITS = {"base_yaw": (-150, 150), "shoulder_pitch": (-20, 180), "elbow_pitch": (-150, 150),
          "wrist_pitch": (-120, 120), "gripper": (-2, 60)}

def build():
    raw = {}
    for name, (fn, _, col) in C.PARTS.items():
        if name == "fit_test":
            continue
        m = C.to_trimesh(fn())
        m.export(os.path.join(MESH, f"{name}.stl"))
        raw[name] = (f"{name}.stl", m, col)
    for old in os.listdir(MESH):
        if old[:-4] not in raw:
            os.remove(os.path.join(MESH, old))
    links = {
        "base_link": [raw["base"]],
        "turntable_link": [raw["turntable"], raw["shoulder_lid"]],
        "upper_arm_link": [raw["upper_arm"], raw["upper_plate"], raw["elbow_lid"]],
        "forearm_link": [raw["forearm"], raw["fore_plate"], raw["wrist_lid"]],
        "head_link": [raw["head"], raw["head_plate"], raw["faceplate"], raw["bill"]],
        "jaw_link": [raw["jaw"]],
    }
    body = "".join(link_xml(n, ms) for n, ms in links.items())
    r = np.radians
    L = {k: (r(a), r(b)) for k, (a, b) in LIMITS.items()}
    up = (0, -1, 0)                          # + raises, for every pitch joint
    joints = (joint_xml("base_yaw", "base_link", "turntable_link", (0, 0, C.TT_UNDER), (0, 0, 1), *L["base_yaw"])
              + joint_xml("shoulder_pitch", "turntable_link", "upper_arm_link", (0, 0, C.SH_Z), up, *L["shoulder_pitch"])
              + joint_xml("elbow_pitch", "upper_arm_link", "forearm_link", (C.L1, 0, 0), up, *L["elbow_pitch"])
              + joint_xml("wrist_pitch", "forearm_link", "head_link", (C.L2, 0, 0), up, *L["wrist_pitch"])
              + joint_xml("gripper", "head_link", "jaw_link", (GX, 0, GZ), (0, 1, 0), *L["gripper"]))
    fixed = fixed_xml("tcp_link", "head_link", TCP) + fixed_xml("camera_link", "head_link", CAM) + fixed_xml("face_link", "head_link", FACE)
    urdf = f"""<?xml version="1.0"?>
<!-- Evin v3: cute 4-DOF desk arm + beak gripper, 5 x Feetech STS3215. Generated by sim/build_urdf.py -->
<robot name="evin">
  <mujoco><compiler meshdir="meshes/" balanceinertia="true" discardvisual="false" fusestatic="false" strippath="false"/></mujoco>
  <material name="cream"><color rgba="0.97 0.93 0.86 1"/></material>
  <material name="coral"><color rgba="0.97 0.52 0.43 1"/></material>
  <material name="ink"><color rgba="0.17 0.18 0.23 1"/></material>
  <material name="servo"><color rgba="0.12 0.12 0.14 1"/></material>
{body}{joints}{fixed}
</robot>
"""
    path = os.path.join(OUT, "evin.urdf")
    open(path, "w").write(urdf)
    geom = {"units": "m", "joints": list(LIMITS), "limits_deg": LIMITS,
            "BASE_Z": C.TT_UNDER / 1000, "SH_Z": C.SH_Z / 1000, "L1": C.L1 / 1000, "L2": C.L2 / 1000,
            "TCP": [v / 1000 for v in TCP], "PRESS": [C.BEAK_X1 / 1000, 0.0, (C.BEAK_Z + 3.0) / 1000], "CAM": [v / 1000 for v in CAM], "FACE": [v / 1000 for v in FACE],
            "GRIP_CLOSED_RAD": float(np.radians(-1)), "GRIP_OPEN_RAD": float(np.radians(55))}
    gp = os.path.normpath(os.path.join(HERE, "..", "code", "evin", "geometry.json"))
    json.dump(geom, open(gp, "w"), indent=2)
    print("wrote", path, "and", gp, f"| shoulder height {C.TT_UNDER + C.SH_Z:.1f} mm")
    return path

if __name__ == "__main__":
    build()

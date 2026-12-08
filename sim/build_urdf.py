"""
Builds robot/ricebot.urdf (+ meshes) from the CAD script.
The URDF loads directly in MuJoCo (mujoco.MjModel.from_xml_path) thanks to the
<mujoco><compiler .../></mujoco> extension block, and in ROS / PyBullet too.

    python build_urdf.py
"""
import os, sys
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cad"))
import arm_cad as C  # noqa: E402

OUT = os.path.join(HERE, "robot")
MESH = os.path.join(OUT, "meshes")
os.makedirs(MESH, exist_ok=True)

PLA_EFFECTIVE = 0.75e-3   # g/mm^3  (PLA 1.24 g/cm3 at ~3 walls + 20 % infill)
SERVO_MASS = 55.0         # g
CAM_MASS = 60.0           # g (J.Burrows CM100 class clip-on webcam, approx.)

# ---- geometry in mm, derived from the CAD parameters
BASE_LIFT = -(C.FLOOR_TOP - 4)                 # table -> base CAD origin (36)
TT_Z = BASE_LIFT + C.TT_UNDER                  # base_link -> turntable underside (50.5)
SH_Y = C.TOWER_Y0 + C.TOP_ABOVE_TAB + C.HORN_STACK - C.HORN_DEPTH   # arm back face (19.5)
SH_Z = C.SH_Z                                  # 51
EL_Z = C.TOP_ABOVE_TAB + C.HORN_STACK - C.HORN_DEPTH                # forearm back face (14.5)
TOOL = (C.L2 + C.FINGER_LEN, 0.0, C.PLATE_T / 2)                     # finger tip in forearm frame
CAM = (C.L2 + 8.0, 0.0, C.END_H + 14.0)                              # approx lens position

# servo / camera boxes: (centre xyz, size xyz, mass) in each link frame (mm, g)
BOXES = {
    "base_link": [((C.BODY_XC, 0, BASE_LIFT - C.TAB_TOP + C.SERVO_H / 2), (C.SERVO_L, C.SERVO_W, C.SERVO_H), SERVO_MASS)],
    "turntable_link": [((0, C.TOWER_Y0 - C.TAB_TOP + C.SERVO_H / 2, SH_Z + C.BODY_XC), (C.SERVO_W, C.SERVO_H, C.SERVO_L), SERVO_MASS)],
    "upper_arm_link": [((C.L1 + C.BODY_XC, 0, -C.TAB_TOP + C.SERVO_H / 2), (C.SERVO_L, C.SERVO_W, C.SERVO_H), SERVO_MASS)],
    "forearm_link": [((C.L2, 0, C.END_H + 15), (25, 65, 30), CAM_MASS)],
}

def part_mesh(fn, lift=0.0):
    m = C.to_trimesh(fn())
    m.apply_translation([0, 0, lift])
    return m

def inertial(mesh, boxes):
    """Combine printed part (uniform density) with servo/camera boxes. Returns kg, m, kg m^2."""
    parts = []
    mesh.density = PLA_EFFECTIVE
    parts.append((mesh.mass, mesh.center_mass, mesh.moment_inertia))
    for c, s, m in boxes:
        sx, sy, sz = s
        I = m / 12 * np.diag([sy**2 + sz**2, sx**2 + sz**2, sx**2 + sy**2])
        parts.append((m, np.array(c, float), I))
    M = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / M
    I = np.zeros((3, 3))
    for m, c, Ic in parts:
        d = c - com
        I += Ic + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return M / 1000, com / 1000, I * 1e-9   # g->kg, mm->m, g mm^2 -> kg m^2

def f(v):
    return " ".join(f"{x:.6g}" for x in v)

def link_xml(name, stl, mesh, boxes, rgba):
    M, com, I = inertial(mesh, boxes)
    vis_boxes = "".join(
        f"""
    <visual><origin xyz="{f(np.array(c)/1000)}"/><geometry><box size="{f(np.array(s)/1000)}"/></geometry>
      <material name="servo"/></visual>
    <collision><origin xyz="{f(np.array(c)/1000)}"/><geometry><box size="{f(np.array(s)/1000)}"/></geometry></collision>"""
        for c, s, _ in boxes)
    return f"""
  <link name="{name}">
    <inertial>
      <origin xyz="{f(com)}"/>
      <mass value="{M:.5f}"/>
      <inertia ixx="{I[0,0]:.4e}" ixy="{I[0,1]:.4e}" ixz="{I[0,2]:.4e}" iyy="{I[1,1]:.4e}" iyz="{I[1,2]:.4e}" izz="{I[2,2]:.4e}"/>
    </inertial>
    <visual><geometry><mesh filename="{stl}" scale="0.001 0.001 0.001"/></geometry>
      <material name="{rgba[0]}"><color rgba="{rgba[1]}"/></material></visual>
    <collision><geometry><mesh filename="{stl}" scale="0.001 0.001 0.001"/></geometry></collision>{vis_boxes}
  </link>"""

# servo: MG996R ~9.4 kg.cm at 5 V -> 0.92 N m ; 0.19 s/60deg -> 5.5 rad/s
def joint_xml(name, parent, child, xyz, rpy, axis, lo, hi):
    return f"""
  <joint name="{name}" type="revolute">
    <parent link="{parent}"/><child link="{child}"/>
    <origin xyz="{f(np.array(xyz)/1000)}" rpy="{f(rpy)}"/>
    <axis xyz="{f(axis)}"/>
    <limit lower="{lo:.4f}" upper="{hi:.4f}" effort="0.92" velocity="5.5"/>
    <dynamics damping="0.05" friction="0.02"/>
  </joint>"""

def build():
    meshes = {
        "base_link": ("base.stl", part_mesh(C.make_base, BASE_LIFT)),
        "turntable_link": ("turntable_tower.stl", part_mesh(C.make_turntable)),
        "upper_arm_link": ("upper_arm.stl", part_mesh(C.make_upper_arm)),
        "forearm_link": ("forearm_camera_finger.stl", part_mesh(C.make_forearm)),
    }
    colours = {"base_link": ("grey", "0.35 0.35 0.38 1"), "turntable_link": ("orange", "0.95 0.55 0.15 1"),
               "upper_arm_link": ("orange", "0.95 0.55 0.15 1"), "forearm_link": ("orange", "0.95 0.55 0.15 1")}
    for name, (stl, m) in meshes.items():
        m.export(os.path.join(MESH, stl))

    links = "".join(link_xml(n, s, m, BOXES[n], colours[n]) for n, (s, m) in meshes.items())
    rad = np.radians
    joints = (
        joint_xml("base_yaw", "base_link", "turntable_link", (0, 0, TT_Z), (0, 0, 0), (0, 0, 1), rad(-90), rad(90))
        # child frame = arm CAD frame: rotate -90 deg about x so the arm plate lies in the x-z plane.
        # axis 0 0 -1 in that frame = rotation about world -y  ->  +q raises the arm.
        + joint_xml("shoulder_pitch", "turntable_link", "upper_arm_link", (0, SH_Y, SH_Z), (-np.pi / 2, 0, 0), (0, 0, -1), rad(-20), rad(160))
        + joint_xml("elbow_pitch", "upper_arm_link", "forearm_link", (C.L1, 0, EL_Z), (0, 0, 0), (0, 0, -1), rad(-150), rad(30))
    )
    fixed = f"""
  <link name="tool_link"/>
  <joint name="tool_fixed" type="fixed"><parent link="forearm_link"/><child link="tool_link"/>
    <origin xyz="{f(np.array(TOOL)/1000)}"/></joint>
  <link name="camera_link"/>
  <joint name="camera_fixed" type="fixed"><parent link="forearm_link"/><child link="camera_link"/>
    <origin xyz="{f(np.array(CAM)/1000)}"/></joint>"""

    urdf = f"""<?xml version="1.0"?>
<!-- RiceBot 3-DOF arm. Generated by sim/build_urdf.py - edit cad/arm_cad.py, not this file. -->
<robot name="ricebot">
  <mujoco>
    <compiler meshdir="meshes/" balanceinertia="true" discardvisual="false" fusestatic="false" strippath="false"/>
  </mujoco>
  <material name="servo"><color rgba="0.1 0.1 0.12 1"/></material>
{links}{joints}{fixed}
</robot>
"""
    path = os.path.join(OUT, "ricebot.urdf")
    open(path, "w").write(urdf.replace('filename="', 'filename="'))
    print("wrote", path)
    # constants the controller/IK uses (mm)
    print(f"shoulder height above table: {TT_Z + SH_Z:.1f} mm, lateral plane offset of tool: {SH_Y + EL_Z + TOOL[2]:.1f} mm")
    print(f"L1={C.L1} mm, tool length from elbow={TOOL[0]:.1f} mm")
    return path

if __name__ == "__main__":
    build()

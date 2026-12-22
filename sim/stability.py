"""Will it tip? Evin standing loose on a desk (rubber pads only), with the real link masses.

    python stability.py

1. how far the centre of mass stays inside the pads, over every pose of the arm (static)
2. dynamic tests: a fast lunge, hard spins with the arm out flat, power lost, holding a weight
Compares the base with and without its steel. Uses robot/evin.urdf and cad/assembly.json.
"""
import json, os
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, "..", "cad", "assembly.json")))
G = json.load(open(os.path.join(HERE, "..", "code", "evin", "geometry.json")))
HINGE = [A["geometry_mm"]["hinge"][0] / 1000, 0, (A["geometry_mm"]["hinge"][1] + A["geometry_mm"]["twist_z"]) / 1000]
PAD_R, PADS, PAD_A0, PAD_D = A["geometry_mm"]["pads"]
J = ["base_yaw", "shoulder_pitch", "elbow_pitch", "wrist_pitch"]       # the twist stays at 0
FRICTION = 0.6                      # rubber pads on a smooth desk, on the low side

def links(steel):
    out = {}
    for l in ET.parse(os.path.join(HERE, "robot", "evin.urdf")).getroot().findall("link"):
        i = l.find("inertial")
        if i is not None:
            t = i.find("inertia").attrib
            out[l.get("name")] = [float(i.find("mass").get("value")), np.array([float(v) for v in i.find("origin").get("xyz").split()]),
                                  [float(t[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]]
    if not steel:
        g = sum(p["grams"] for p in A["parts"] if p["part"] == "ballast") / 1000
        m, c, I = out["base_link"]
        out["base_link"] = [m - g, (m * c - g * np.array([0.012, 0, 0.012])) / (m - g), [v * (m - g) / m for v in I]]
    return out

def model(steel, load):
    L = links(steel); f = lambda v: " ".join(f"{x:.6g}" for x in v)
    inert = lambda n: f'<inertial pos="{f(L[n][1])}" mass="{L[n][0]}" fullinertia="{f(L[n][2])}"/>'
    a = np.radians(PAD_A0 + 360 / PADS * np.arange(PADS)); r = PAD_R / 1000
    pads = "".join(f'<geom type="cylinder" size="{PAD_D/2000} .001" pos="{r*np.cos(t):.5f} {r*np.sin(t):.5f} .001" friction="{FRICTION} .01 .0001"/>' for t in a)
    j = lambda n, ax: f'<joint name="{n}" axis="{ax}" damping=".05" armature=".01"/>'
    act = "".join(f'<position joint="{n}" kp="{k}" kv="{v}" forcerange="-2.2 2.2"/>' for n, k, v in zip(J, (30, 60, 40, 20), (1, 2, 1.4, .6)))
    t = G["TCP"]
    m = mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep=".001" integrator="implicitfast"/><worldbody>
      <geom type="plane" size="2 2 .1" friction="{FRICTION} .01 .0001"/>
      <body name="base"><freejoint/>{inert("base_link")}{pads}
      <body pos="0 0 {G['BASE_Z']}">{j(J[0], "0 0 1")}{inert("turntable_link")}
      <body pos="0 0 {G['SH_Z']}">{j(J[1], "0 -1 0")}{inert("upper_arm_link")}
      <body pos="{G['L1']} 0 0">{j(J[2], "0 -1 0")}{inert("forearm_link")}
      <body pos="{G['L2']} 0 0">{j(J[3], "0 -1 0")}{inert("wrist_link")}<body pos="0 0 {G['TWIST_Z']}">{inert("head_link")}</body>
        <body pos="{f(HINGE)}">{inert("jaw_link")}</body>
        <body name="load" pos="{f([t[0], 0, t[2] + G['TWIST_Z']])}"><geom type="sphere" size=".001" mass="{max(load, 1e-6)}" contype="0" conaffinity="0"/></body>
      </body></body></body></body></body></worldbody><actuator>{act}</actuator></mujoco>''')
    return m, mujoco.MjData(m)

def margin(steel, load):
    """Smallest distance (mm) from the centre of mass to the edge of the pads, over all poses above the desk."""
    m, d = model(steel, load); worst = 1e9
    for sh in range(-15, 196, 15):
        for el in range(-105, 106, 15):
            for wr in range(-105, 61, 15):
                d.qpos[3] = 1; d.qpos[7:11] = np.radians([0, sh, el, wr]); mujoco.mj_forward(m, d)
                if d.body("load").xpos[2] > 0.005:
                    c = d.subtree_com[1]; worst = min(worst, PAD_R * np.cos(np.pi / PADS) - 1000 * np.hypot(c[0], c[1]))
    return worst

def run(steel, load, path, limp=False):
    """path: [(time s, [yaw, shoulder, elbow, wrist] deg)]. Returns what happened."""
    m, d = model(steel, load); T = np.array([p[0] for p in path]); Q = np.radians([p[1] for p in path])
    d.qpos[7:11] = Q[0]; d.ctrl[:] = Q[0]; worst = 0
    while d.time < T[-1] + 1.5:
        d.ctrl[:] = [np.interp(d.time, T, Q[:, k]) for k in range(4)]
        if limp and d.time > 0.5:
            m.actuator_gainprm[:] = 0; m.actuator_biasprm[:] = 0
        mujoco.mj_step(m, d)
        tilt = np.degrees(np.arccos(np.clip(d.xmat[1].reshape(3, 3)[2, 2], -1, 1))); worst = max(worst, tilt)
        if tilt > 45:
            return "falls over"
    return f"stays up (tilts {worst:.1f} deg, slides {1000 * np.hypot(*d.qpos[:2]):.0f} mm)"

if __name__ == "__main__":
    flat = [0, 0, 0, 0]; low = [20, 0, 0]
    swing = lambda s: [(0, [-115] + low), (.4, [-115] + low), (.4 + 230 / s, [115] + low)]
    lunge = [(0, [0, 150, -100, -60]), (.4, [0, 150, -100, -60]), (1.1, [0, 20, -10, -40]), (1.2, [0, 20, -10, -40]), (1.9, [0, 150, -100, -60])]
    for steel in (False, True):
        g = sum(v[0] for v in links(steel).values()) * 1000
        print(f"\n{'with' if steel else 'WITHOUT'} the steel ({g:.0f} g): centre of mass inside the pads by at least "
              f"{margin(steel, 0):.0f} mm empty, {margin(steel, .1):.0f} mm with 100 g")
        for name, args in (("lunge out and back, 0.7 s each way", (0, lunge)), ("spin 230 deg at 90 deg/s, arm out", (0, swing(90))),
                           ("spin 230 deg at 180 deg/s, arm out", (0, swing(180))), ("power lost with the arm out flat", (0, [(0, flat)], True)),
                           ("hold 100 g out flat", (.1, [(0, flat)])), ("hold 200 g out flat", (.2, [(0, flat)]))):
            print(f"  {name:38s} {run(steel, *args)}")

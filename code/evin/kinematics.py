"""Forward / inverse kinematics for Evin mk2 (metres, radians). Constants come from
geometry.json, written by sim/build_urdf.py from the CAD, so code, URDF and parts agree.

World frame: origin on the desk under the base axis, x forward, z up. The arm is planar
(all pitch servos are centred on one mid-plane), so there is no sideways offset.
  q0 base_yaw (+ = turn left), q1 shoulder (0 = upper arm level), q2 elbow (0 = straight),
  q3 wrist (0 = head in line with forearm), q4 gripper (+ = beak opens)
Head pitch = q1 + q2 + q3 = angle of the face direction above horizontal (-90 = looking down).
"""
import json, os
import numpy as np

G = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "geometry.json")))
BASE_Z, SH_Z, L1, L2 = G["BASE_Z"], G["SH_Z"], G["L1"], G["L2"]
TCP, CAM = np.array(G["TCP"]), np.array(G["CAM"])
PRESS = np.array(G.get("PRESS", G["TCP"]))      # the upper bill's tip: what presses switches
SHOULDER_HEIGHT = BASE_Z + SH_Z
LIMITS = np.radians(np.array([G["limits_deg"][j] for j in G["joints"]]))
# OpenCV camera axes in the head frame: x_cv right = -y, y_cv down = -z, z_cv forward = +x
R_HEAD_CV = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)

def _ry(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def _rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def _T(R=np.eye(3), p=(0, 0, 0)):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p; return T

def head_pose(q):
    q0, q1, q2, q3 = q[:4]
    return (_T(_rz(q0), (0, 0, SHOULDER_HEIGHT)) @ _T(_ry(-q1)) @ _T(p=(L1, 0, 0)) @ _T(_ry(-q2))
            @ _T(p=(L2, 0, 0)) @ _T(_ry(-q3)))

def tcp(q, tool=None):
    """World position of a point on the head (default: the TCP, centre of a held block)."""
    return (head_pose(q) @ np.append(TCP if tool is None else tool, 1))[:3]

def camera_pose(q):
    return head_pose(q) @ _T(R_HEAD_CV, CAM)

def ik(p, pitch=-np.pi / 2, elbow_up=True, tool=None):
    """Joints q0..q3 putting the TCP (or another head point, `tool`) at world point p with the
    head pitched by `pitch`."""
    T = TCP if tool is None else np.asarray(tool)
    x, y, z = p
    r = np.hypot(x, y)
    if r < 1e-4:
        raise ValueError("target on the base axis")
    q0 = np.arctan2(y, x)
    h = z - SHOULDER_HEIGHT
    c, s = np.cos(pitch), np.sin(pitch)
    wr = r - T[0] * c + T[2] * s               # wrist axis in the arm plane
    wh = h - T[0] * s - T[2] * c
    c2 = (wr * wr + wh * wh - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if abs(c2) > 1:
        raise ValueError(f"out of reach ({np.hypot(wr, wh)*1000:.0f} mm from shoulder, max {(L1+L2)*1000:.0f})")
    q2 = -np.arccos(c2) if elbow_up else np.arccos(c2)
    q1 = np.arctan2(wh, wr) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    q = np.array([q0, q1, q2, pitch - q1 - q2])
    if np.any(q < LIMITS[:4, 0] - 1e-6) or np.any(q > LIMITS[:4, 1] + 1e-6):
        raise ValueError(f"needs joints {np.degrees(q).round(0)} deg, outside limits")
    return q

def ik_best(p, pitches=(-90, -75, -60, -105, -45, -30, 0), elbow_up=True):
    last = None
    for d in pitches:
        try:
            return ik(p, np.radians(d), elbow_up)
        except ValueError as e:
            last = e
    raise last

def line(p0, p1, step=0.004):
    n = max(2, int(np.ceil(np.linalg.norm(np.subtract(p1, p0)) / step)) + 1)
    return [np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * t for t in np.linspace(0, 1, n)]

def pixel_to_desk(u, v, q, K, z_plane=0.0):
    """Ray from the head camera through pixel (u, v), intersected with the plane z = z_plane."""
    T = camera_pose(q)
    d = T[:3, :3] @ np.linalg.solve(K, np.array([u, v, 1.0]))
    o = T[:3, 3]
    if abs(d[2]) < 1e-9:
        return None
    t = (z_plane - o[2]) / d[2]
    return o + t * d if t > 0 else None

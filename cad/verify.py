"""Manufacturability + assembly check for Evin's printed parts.

    python cad/arm_cad.py && python sim/build_urdf.py && python sim/build_scene.py && python cad/verify.py

1. every print-oriented STL in stl/: watertight, fits a 220 x 220 x 250 mm bed, flat on the bed,
   overhang area beyond 45 degrees, thin walls (ray cast through the part from each face)
2. the assembled robot (URDF meshes incl. the servo bodies): parts that overlap each other
3. every joint swept through its limits: links (and their servos, posts and drums) hitting each other

Writes docs/cad_verification.md.
"""
import os, sys, itertools
import numpy as np, trimesh, mujoco
from manifold3d import Manifold, Mesh
import xml.etree.ElementTree as ET

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BED = (220, 220, 250)
SKIRT = 7.0        # mm the slicer's skirt runs outside the part (PrusaSlicer: 6 mm distance + one line); must stay on the bed
TOL = 5.0          # mm^3 of overlap that counts as a real clash (mesh noise / intended press fits are below this)
out = []
def say(s=""):
    print(s); out.append(s)

# ------------------------------------------------------------------ 1. parts as printed
say("## 1. Parts, in print orientation\n")
say("| part | watertight, one piece | size (mm) | fits bed (with skirt) | on bed | overhang > 45° | of it needing support | walls < 1.2 mm | thinnest wall (1st pct) |")
say("|---|---|---|---|---|---|---|---|---|")
problems = []
for f in sorted(os.listdir(os.path.join(ROOT, "stl"))):
    if not f.endswith(".stl"):
        continue
    m = trimesh.load(os.path.join(ROOT, "stl", f), process=True)
    name = f[:-4]
    if name == "fit_test":
        continue
    one = m.is_watertight and m.body_count == 1
    ext = m.extents
    fits = all(e <= b for e, b in zip(sorted(ext[:2] + 2 * SKIRT) + [ext[2]], sorted(BED[:2]) + [BED[2]]))
    a = m.area_faces; n = m.face_normals; c = m.triangles_center
    on_bed = a[(n[:, 2] < -0.99) & (c[:, 2] < 0.05)].sum()
    over = (n[:, 2] < -np.cos(np.radians(45))) & (c[:, 2] > 0.3)
    # an overhang only needs support if there is a real drop under it (short drops bridge fine)
    o = c[over] - [0, 0, 1e-3]
    loc, ri, _ = m.ray.intersects_location(o, np.tile([0, 0, -1.0], (len(o), 1)), multiple_hits=False)
    drop = o[:, 2].copy(); drop[ri] = np.minimum(drop[ri], o[ri, 2] - loc[:, 2])
    support = a[over][drop > 5].sum()
    # wall thickness: from just inside every face straight through to the opposite wall
    # (only hits on a roughly parallel opposite face count, so sharp edges and chamfers aren't "walls")
    org = c - n * 1e-3
    loc, ri, ti = m.ray.intersects_location(org, -n, multiple_hits=False)
    t = np.full(len(a), np.inf)
    par = (m.face_normals[ti] * n[ri]).sum(1) < -0.8
    t[ri[par]] = np.linalg.norm(loc[par] - org[ri[par]], axis=1)
    thin = a[t < 1.2].sum() / a.sum() * 100
    t2 = np.percentile(t[np.isfinite(t)], 1)
    say(f"| {name} | {'yes' if one else '**NO**'} | {ext[0]:.0f} × {ext[1]:.0f} × {ext[2]:.0f} | {'yes' if fits else '**NO**'} | "
        f"{on_bed/100:.1f} cm² | {a[over].sum()/100:.1f} cm² | {support/100:.1f} cm² | {thin:.1f} % | {t2:.2f} mm |")
    if not one or not fits or on_bed < 100:
        problems.append(f"{name}: watertight/one piece={one} fits={fits} bed contact={on_bed:.0f} mm²")
say()

# ------------------------------------------------------------------ 2 + 3. assembly
os.chdir(os.path.join(ROOT, "sim"))
mj = mujoco.MjModel.from_xml_path("scene.xml"); d = mujoco.MjData(mj)
urdf = ET.parse("robot/evin.urdf").getroot()
items = []                                    # (link, mesh name, Manifold in link frame)
cache = {}
def manifold(stl):
    if stl not in cache:
        t = trimesh.load(os.path.join("robot", "meshes", stl), process=True)
        t.apply_scale(1.0)                     # meshes are in mm; the URDF scales them by 0.001
        cache[stl] = Manifold(Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))
    return cache[stl]
for link in urdf.findall("link"):
    for v in link.findall("visual"):
        stl = v.find("geometry/mesh").get("filename")
        items.append((link.get("name"), stl[:-4], manifold(stl)))
links = sorted({l for l, _, _ in items}, key=[l.get("name") for l in urdf.findall("link")].index)

def placed(q):
    for j, v in q.items():
        d.qpos[mj.jnt_qposadr[mj.joint(j).id]] = np.radians(v)
    mujoco.mj_forward(mj, d)
    P = {}
    for l in links:
        b = mj.body(l).id
        R, p = d.xmat[b].reshape(3, 3), d.xpos[b] * 1000
        P[l] = np.hstack([R, p[:, None]]).tolist()
    return [(l, n, M.transform(P[l])) for l, n, M in items]

def overlaps(placed_items, pairs=None):
    res = []
    for (l1, n1, a), (l2, n2, b) in itertools.combinations(placed_items, 2):
        if pairs and (l1, l2) not in pairs and (l2, l1) not in pairs:
            continue
        k1, k2 = n1.split("_")[-1], n2.split("_")[-1]
        if k1 == k2 and {n1.split("_")[0], n2.split("_")[0]} == {"horn", "servo"}:
            continue                           # a horn sits on its own servo's hub
        ba, bb = a.bounding_box(), b.bounding_box()
        if any(ba[i + 3] < bb[i] or bb[i + 3] < ba[i] for i in range(3)):
            continue
        v = (a ^ b).volume()
        if v > TOL:
            res.append((v, l1, n1, l2, n2))
    return sorted(res, reverse=True)

J = ["base_yaw", "shoulder_pitch", "elbow_pitch", "wrist_pitch", "gripper"]
LIM = {j: np.degrees(mj.jnt_range[mj.joint(j).id]) for j in J}
HOME = {"base_yaw": 0, "shoulder_pitch": 90, "elbow_pitch": -30, "wrist_pitch": -60, "gripper": 0}

say("## 2. Assembled robot (home pose): overlapping parts\n")
clash = overlaps(placed(HOME))
if not clash:
    say(f"No two parts (printed parts, servos, horns, drums) overlap by more than {TOL} mm³.")
for v, l1, n1, l2, n2 in clash:
    say(f"- {n1} ({l1}) × {n2} ({l2}): {v:.0f} mm³")
    problems.append(f"home pose: {n1} x {n2} {v:.0f} mm3")
say()

say("## 3. Joint sweeps (5° steps, the other joints at home)\n")
chain = ["base_link", "turntable_link", "upper_arm_link", "forearm_link", "head_link", "jaw_link"]
neighbours = {(a, b) for i, a in enumerate(chain) for b in chain[i + 1:]}
say("| joint | limits (°) | collision-free range (°) | what hits first (below / above) |")
say("|---|---|---|---|")
safe = {}
for j in J[1:]:
    lo, hi = LIM[j]
    res = {}
    for ang in np.arange(np.ceil(lo / 5) * 5, hi + 0.1, 5):
        q = dict(HOME); q[j] = float(ang)
        c = overlaps(placed(q), neighbours)
        res[float(ang)] = c[0] if c else None
    angs = sorted(res)
    ref = min(angs, key=lambda a: abs(a - HOME[j]))
    if res[ref]:
        say(f"| {j} | {lo:.0f} … {hi:.0f} | clash at home | {res[ref][2]} × {res[ref][4]} |"); problems.append(f"{j}: clash at home"); continue
    i0 = i1 = angs.index(ref)
    while i0 > 0 and res[angs[i0 - 1]] is None: i0 -= 1
    while i1 < len(angs) - 1 and res[angs[i1 + 1]] is None: i1 += 1
    safe[j] = (angs[i0], angs[i1])
    hit = lambda k: "—" if k is None or res[angs[k]] is None else f"{res[angs[k]][2]} × {res[angs[k]][4]} at {angs[k]:.0f}°"
    say(f"| {j} | {lo:.0f} … {hi:.0f} | {angs[i0]:.0f} … {angs[i1]:.0f} | {hit(i0 - 1 if i0 > 0 else None)} / {hit(i1 + 1 if i1 < len(angs) - 1 else None)} |")
    if (angs[i0], angs[i1]) != (angs[0], angs[-1]):
        problems.append(f"{j}: collision-free {angs[i0]:.0f}..{angs[i1]:.0f} deg vs limits {lo:.0f}..{hi:.0f}")
say()
rng = np.random.default_rng(1)
N = 300; bad = []
for _ in range(N):
    q = {j: float(rng.uniform(*LIM[j])) for j in J}; q["gripper"] = float(rng.uniform(0, 60))
    c = overlaps(placed(q), neighbours)
    if c: bad.append((c[0][2], c[0][4]))
from collections import Counter
say(f"Random poses inside the limits: {N - len(bad)}/{N} clear. " + ("" if not bad else
    "The rest fold the arm back onto itself (" + ", ".join(f"{a} × {b}: {n}" for (a, b), n in Counter(bad).most_common(4)) +
    ") — joint limits can't rule those out; the skills only use the poses in section 4."))
say()
say("## 4. Working poses the skills use\n")
sys.path.insert(0, os.path.join(ROOT, "code"))
from evin import kinematics as K, config
from evin.robot import HOME_DEG
POSES = {"home (tucked)": dict(zip(J, HOME_DEG)), "survey": dict(zip(J, config.DEFAULTS["skills"]["survey_pose_deg"])),
         "watch the cooker": dict(zip(J, config.DEFAULTS["switches"]["cooker"]["observe_pose_deg"]))}
for name, r, z, pitch, tool in (("pick at 130 mm", 0.13, 0.013, -90, None), ("pick at 170 mm", 0.17, 0.013, -90, None),
                                ("carry at 80 mm high, 180 mm out", 0.18, 0.08, -45, None), ("press a switch 160 mm out, 100 mm up", 0.16, 0.10, -45, K.PRESS)):
    qq = K.ik([r, 0, z], np.radians(pitch), tool=tool)
    POSES[name] = dict(zip(J, list(np.degrees(qq)) + [0]))
for name, q in POSES.items():
    if q is None: continue
    q = dict(HOME, **q); c = overlaps(placed(q), neighbours)
    say(f"- {name}: " + ("clear" if not c else ", ".join(f"{x[2]} × {x[4]} {x[0]:.0f} mm³" for x in c)))
    if c: problems.append(f"pose {name}: clash")
say()
say("## Verdict\n")
say("All clear." if not problems else "\n".join(f"- {p}" for p in problems))
open(os.path.join(ROOT, "docs", "cad_verification.md"), "w").write("# Evin CAD verification\n\nGenerated by `cad/verify.py`.\n\n" + "\n".join(out) + "\n")
print("\nsafe ranges:", safe)

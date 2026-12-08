"""
Parametric CAD for the RiceBot 3-DOF arm (MG996R servos).

Run:  pip install manifold3d trimesh numpy
      python arm_cad.py            -> writes ../stl/*.stl

All units mm. Measure YOUR servos and horns with calipers and edit the
PARAMETERS block before printing - cheap MG996R clones vary by ~0.5 mm.
Print horn_fit_test.stl first to dial in the horn recess.
"""
import os
import numpy as np
import trimesh
from manifold3d import Manifold, CrossSection

# ----------------------------------------------------------------- PARAMETERS
# MG996R servo body (frame: spline axis at x=0,y=0; body bottom z=0; spline points +z)
SERVO_L = 40.7          # body length (along x)
SERVO_W = 19.7          # body width  (along y)
SERVO_H = 40.0          # body height excl. spline
SPLINE_OFF = 10.2       # spline centre to the near end of the body
TAB_TOP = 29.0          # body bottom -> top face of the mounting tabs
HOLE_DX = 49.5          # tab hole spacing along length
HOLE_DY = 10.0          # tab hole spacing across width
PILOT_D = 2.5           # pilot hole for the self-tapping screws supplied with the servo
HORN_STACK = 6.0        # servo body top -> outer face of the fitted horn

# Double-sided (bar) horn supplied with the MG996R
HORN_HUB_D = 12.0
HORN_TIP_D = 6.0
HORN_ARM = 15.0         # centre -> centre of tip circle
HORN_DEPTH = 2.5        # recess depth (horn arm thickness)
HORN_CLR = 0.35         # clearance added around horn outline (tune with fit test)

CLR = 0.4               # general clearance for servo windows
PLATE_T = 6.0           # arm plate thickness
L1 = 100.0              # shoulder -> elbow
L2 = 90.0               # elbow -> camera end-plate
SHOULDER_H = 45.0       # shoulder axis height above turntable top
FINGER_LEN = 28.0       # pusher finger beyond the end plate

SEG = 64

# Derived servo numbers
BODY_X0 = -(SERVO_L - SPLINE_OFF)       # -30.5
BODY_X1 = SPLINE_OFF                    # +10.2
BODY_XC = (BODY_X0 + BODY_X1) / 2
HOLES = [(BODY_XC + s * HOLE_DX / 2, t * HOLE_DY / 2) for s in (-1, 1) for t in (-1, 1)]
TOP_ABOVE_TAB = SERVO_H - TAB_TOP       # 11.0 : body sticking out above the tab face

# ----------------------------------------------------------------- helpers
def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])

def cyl(r, z0, z1, x=0, y=0, seg=SEG):
    return Manifold.cylinder(z1 - z0, r, r, seg).translate([x, y, z0])

def circle2d(r, x=0, y=0):
    return CrossSection.circle(r, SEG).translate([x, y])

def horn_outline(clr):
    hub = circle2d(HORN_HUB_D / 2 + clr)
    a = CrossSection.batch_hull([hub, circle2d(HORN_TIP_D / 2 + clr, HORN_ARM, 0)])
    b = CrossSection.batch_hull([hub, circle2d(HORN_TIP_D / 2 + clr, -HORN_ARM, 0)])
    return a + b

def horn_recess(z_face, up=True, clr=HORN_CLR):
    """Keyed recess for the bar horn plus centre screw hole and counterbore.
    z_face = the plate face the horn sits against. up=True -> plate is above z_face."""
    rec = horn_outline(clr).extrude(HORN_DEPTH)
    screw = cyl(1.7, -50, 50)
    if up:
        rec = rec.translate([0, 0, z_face])
        cb = cyl(3.6, z_face + HORN_DEPTH + 1.5, z_face + 100)
    else:
        rec = rec.translate([0, 0, z_face - HORN_DEPTH])
        cb = cyl(3.6, z_face - 100, z_face - HORN_DEPTH - 1.5)
    return rec + screw + cb

def servo_window_and_holes(t0, t1):
    """Servo cut-outs in servo frame (x along length, y width) through z in [t0,t1]."""
    w = box(BODY_X0 - CLR, BODY_X1 + CLR, -SERVO_W / 2 - CLR, SERVO_W / 2 + CLR, t0 - 1, t1 + 1)
    for hx, hy in HOLES:
        w = w + cyl(PILOT_D / 2, t0 - 1, t1 + 1, hx, hy, 24)
    return w

def ziptie_slot(x, y, z0, z1, along_x=True):
    return box(x - 2, x + 2, y - 1, y + 1, z0, z1) if along_x else box(x - 1, x + 1, y - 2, y + 2, z0, z1)

# ----------------------------------------------------------------- base servo geometry (base frame)
# Base servo stands upright, spline up on the base axis; its tab top face at z=0.
BASE_HORN_FACE = TOP_ABOVE_TAB + HORN_STACK          # 17.0
TT_UNDER = BASE_HORN_FACE - HORN_DEPTH                # turntable underside (14.5)
RING_TOP = TT_UNDER - 0.6                             # support ring top (gap 0.6)
BODY_BOTTOM = -TAB_TOP                                # -29
FLOOR_TOP = BODY_BOTTOM - 3

def make_base():
    r_in, r_out = 41.0, 46.0
    floor = box(-60, 60, -60, 60, FLOOR_TOP - 4, FLOOR_TOP)
    for sx in (-1, 1):
        for sy in (-1, 1):
            floor = floor - cyl(2.4, FLOOR_TOP - 10, FLOOR_TOP + 1, sx * 50, sy * 50)
    tube = cyl(r_out, FLOOR_TOP, RING_TOP) - cyl(r_in, FLOOR_TOP - 1, RING_TOP + 1)
    pillars = Manifold()
    for hx in (BODY_XC - HOLE_DX / 2, BODY_XC + HOLE_DX / 2):
        pillars = pillars + box(hx - 6, hx + 6, -12, 12, FLOOR_TOP, 0)
    body_env = box(BODY_X0 - CLR, BODY_X1 + CLR, -SERVO_W / 2 - CLR, SERVO_W / 2 + CLR, FLOOR_TOP - 1, 50)
    pillars = (pillars - body_env) ^ cyl(r_out - 0.5, FLOOR_TOP - 1, 1)
    for hx, hy in HOLES:
        pillars = pillars - cyl(PILOT_D / 2, -12, 1, hx, hy, 24)
    # cable slot on -x side, plus a wide slot for the PCA9685 wires
    slot = box(-8, 8, 30, 60, FLOOR_TOP, FLOOR_TOP + 12)
    return (floor + tube + pillars) - slot

# ----------------------------------------------------------------- turntable + shoulder tower
TT_T = 6.0
TOWER_Y0 = 5.0           # tower back face (shoulder servo tabs press here)
TOWER_T = 5.0
SH_Z = TT_T + SHOULDER_H # shoulder axis height in turntable frame (0 = turntable underside)

def shoulder_servo_to_tt(m):
    """Map servo frame -> turntable frame: servo x->+z (spline at top), servo y->x, servo z->+y,
    tab top face (servo z=TAB_TOP) at y=TOWER_Y0, spline at (x=0, z=SH_Z)."""
    # rotate: servo z -> +y, servo x -> +z, servo y -> +x  (cyclic permutation)
    return m.warp_batch(lambda p: np.stack([p[:, 1], p[:, 2] - TAB_TOP + TOWER_Y0, p[:, 0] + SH_Z], 1))

def make_turntable():
    disc = cyl(50, 0, TT_T)
    disc = disc - horn_recess(0, up=True)
    tower_z1 = SH_Z + BODY_XC + HOLE_DX / 2 + 7
    tower = box(-16.5, 16.5, TOWER_Y0, TOWER_Y0 + TOWER_T, TT_T - 0.01, tower_z1)
    # side gussets behind the tower (clear of the servo body) and small ones in front
    gus = Manifold()
    for sx in (-16.5, 12.5):
        tri = CrossSection([[(TOWER_Y0 + 0.01, 0), (TOWER_Y0 + 0.01, 42), (TOWER_Y0 - 28, 0)]]).extrude(4)
        tri = tri.warp_batch(lambda p, sx=sx: np.stack([p[:, 2] + sx, p[:, 0], p[:, 1] + TT_T - 0.01], 1))
        gus = gus + tri
        tri2 = CrossSection([[(TOWER_Y0 + TOWER_T - 0.01, 0), (TOWER_Y0 + TOWER_T + 6, 0), (TOWER_Y0 + TOWER_T - 0.01, 22)]]).extrude(4)
        tri2 = tri2.warp_batch(lambda p, sx=sx: np.stack([p[:, 2] + sx, p[:, 0], p[:, 1] + TT_T - 0.01], 1))
        gus = gus + tri2
    cut = shoulder_servo_to_tt(servo_window_and_holes(TAB_TOP - 1, TAB_TOP + TOWER_T + 1))
    # keep the horn-screw counterbore reachable: centre access hole is under the servo, so
    # the turntable must be screwed to the base horn BEFORE fitting the shoulder servo.
    part = disc + tower + gus - cut
    # cable pass-through for the shoulder servo lead
    part = part - box(-6, 6, -40, -20, -1, TT_T + 1)
    return part

# ----------------------------------------------------------------- upper arm (local: shoulder at origin, back face z=0)
def make_upper_arm():
    outline = CrossSection.batch_hull([circle2d(17), CrossSection.square([60, 34]).translate([L1 - 40, -17])])
    plate = outline.extrude(PLATE_T)
    plate = plate - horn_recess(0, up=True)
    # elbow servo: servo frame x -> arm +x, servo z -> arm +z, tab top at z=0
    win = servo_window_and_holes(-1, PLATE_T + 1).translate([L1, 0, 0])
    plate = plate - win
    for x in (35, 50):
        plate = plate - ziptie_slot(x, 13, -1, PLATE_T + 1) - ziptie_slot(x, -13, -1, PLATE_T + 1)
    # lightening slot
    plate = plate - CrossSection.batch_hull([circle2d(5, 30, 0), circle2d(5, 52, 0)]).extrude(PLATE_T + 2).translate([0, 0, -1])
    return plate

# ----------------------------------------------------------------- forearm + camera plate + pusher finger
END_T = 4.0
END_H = 36.0
END_W = 44.0

def make_forearm():
    outline = CrossSection.batch_hull([circle2d(15), circle2d(11, L2 - 6, 0)])
    plate = outline.extrude(PLATE_T)
    plate = plate - horn_recess(0, up=True)
    end = box(L2 - END_T, L2, -END_W / 2, END_W / 2, 0, END_H)
    # gussets between forearm and end plate
    gus = Manifold()
    for y in (-8, 4):
        tri = CrossSection([[(L2 - END_T + 0.01, PLATE_T - 0.01), (L2 - END_T + 0.01, 24), (L2 - 26, PLATE_T - 0.01)]]).extrude(4)
        gus = gus + tri.warp_batch(lambda p, y=y: np.stack([p[:, 0], y + 4 - p[:, 2], p[:, 1]], 1))
    # pusher finger: continues the plate past the end plate, rounded tip
    finger = CrossSection.batch_hull([CrossSection.square([1, 14]).translate([L2 - 1, -7]),
                                      circle2d(6, L2 + FINGER_LEN - 6, 0)]).extrude(PLATE_T)
    part = plate + end + gus + finger
    # 1/4" camera hole and zip-tie slots on the end plate (camera clips over the top edge)
    hole = Manifold.cylinder(20, 3.3, 3.3, 32).rotate([0, 90, 0]).translate([L2 - 10, 0, 24])
    slots = Manifold()
    for y in (-15, 15):
        for z in (14, 30):
            slots = slots + box(L2 - 10, L2 + 5, y - 2, y + 2, z - 1, z + 1)
    for x in (25, 45):
        slots = slots + ziptie_slot(x, 10, -1, PLATE_T + 1) + ziptie_slot(x, -10, -1, PLATE_T + 1)
    return part - hole - slots

# ----------------------------------------------------------------- horn fit test coupon
def make_horn_test():
    parts = Manifold()
    for i, c in enumerate((0.2, 0.35, 0.5)):
        tile = box(-22, 22, -10, 10, 0, 4) - horn_outline(c).extrude(HORN_DEPTH).translate([0, 0, 4 - HORN_DEPTH])
        tile = tile - cyl(1.7, -1, 5)
        # notch count = clearance index (1,2,3 notches)
        for k in range(i + 1):
            tile = tile - box(-20 + k * 3, -19 + k * 3, -11, -8, 2, 5)
        parts = parts + tile.translate([0, i * 24, 0])
    return parts

# ----------------------------------------------------------------- export
def to_trimesh(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)

PARTS = {
    "base": make_base,
    "turntable_tower": make_turntable,
    "upper_arm": make_upper_arm,
    "forearm_camera_finger": make_forearm,
    "horn_fit_test": make_horn_test,
}

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stl")
    os.makedirs(out, exist_ok=True)
    for name, fn in PARTS.items():
        tm = to_trimesh(fn())
        # put every part flat on the bed at z=0
        tm.apply_translation([0, 0, -tm.bounds[0][2]])
        tm.export(os.path.join(out, f"{name}.stl"))
        print(f"{name:24s} watertight={tm.is_watertight} vol={tm.volume/1000:6.1f} cm3 "
              f"size={np.round(tm.extents,1)}")

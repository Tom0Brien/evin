"""
Parametric CAD for Evin v3: a cute desk arm with 5 x Feetech STS3215 12 V bus servos.

Look: enclosed, rounded box links with round joint hubs and dark side plates; a soft head with
an OLED face, a USB camera and a beak-like gripper ("mouth") under the chin.

Every pitch servo sits in the distal end of the link before it, with its body centred on the
arm's mid-plane, so the whole arm is planar (no sideways offset):
  base yaw  -> base dome            shoulder pitch -> turntable tower
  elbow     -> upper arm end        wrist pitch    -> forearm end      gripper -> head chin
Every joint is held on BOTH sides: the servo horn drives one cheek, and the other cheek
(a bolt-on dark side plate) turns on a 6800ZZ bearing (10x19x5) riding on a boss of the
servo-housing lid.

Run:  pip install manifold3d trimesh numpy ;  python arm_cad.py  -> ../stl/*.stl
All dimensions mm. Measure your servo and horn with calipers and edit PARAMETERS first;
print fit_test.stl before the big parts.
"""
import os
import numpy as np
import trimesh
from manifold3d import Manifold, CrossSection

SEG = 64

# ============================================================== PARAMETERS
# STS3215 case 45.2 x 24.7 x 35 mm overall (incl. output hub). Servo frame used here:
#   output axis = +z through (0, 0); case top face at z = 0; case body z in [-S_H, 0];
#   length along x with the output axis S_OFF from the near end; width along y.
S_L, S_W, S_H = 45.2, 24.7, 32.5
S_OFF = 11.5               # output axis -> near end of the case   (measure yours!)
S_HUB = 2.5                # output hub height above the case face
S_CLR = 0.35               # pocket clearance per side
S_MID = S_H / 2            # case mid-plane sits on the arm mid-plane
# disc horn that ships with the servo
HORN_D, HORN_T, HORN_PCD, HORN_HOLE = 22.0, 3.0, 14.0, 2.2
# 6800ZZ bearing on the idle side of every pitch joint
BRG_ID, BRG_OD, BRG_W = 10.0, 19.0, 5.0

L1, L2 = 120.0, 110.0      # shoulder -> elbow, elbow -> wrist
HUB_R = 24.0               # joint hub (cheek) radius
CHEEK_T = 6.0
GAP = 0.5
BODY_Z = 17.5              # half-height of the box links
ROUND = 7.0                # edge rounding of the box links
SWEEP_R = 24.5             # clearance radius around each joint for the previous housing

# y-planes (y = joint axis direction, + = horn side), shared by every pitch joint
Y_FACE = S_MID                          # 16.25 servo output face
Y_DRIVE_IN = Y_FACE + S_HUB             # 18.75 drive cheek inner face (sits on the hub)
Y_DRIVE_OUT = Y_DRIVE_IN + CHEEK_T      # 24.75
Y_WALL_P = Y_DRIVE_IN - GAP             # 18.25 max +y of a housing (under the next drive cheek)
Y_CASE_BACK = -S_MID                    # -16.25 housing is open here; the lid closes it
Y_LID_OUT = Y_CASE_BACK - 3.0           # -19.25
Y_IDLE_IN = Y_LID_OUT - 1.0             # -20.25 side plate inner face
Y_IDLE_OUT = Y_IDLE_IN - CHEEK_T        # -26.25

# base + shoulder
BASE_FACE = 39.0                        # base servo case top (desk = 0)
TT_UNDER = BASE_FACE + S_HUB + HORN_T - 2.5   # turntable underside (horn in a 2.5 mm recess)
TT_T = 7.0
SH_UP = 37.5                            # shoulder axis above the turntable top
SH_Z = TT_T + SH_UP                     # in the turntable frame (z = 0 underside)

# head (head frame = wrist axis at origin, x forward, y = axis, z up)
HEAD_X0, HEAD_X1 = 27.0, 74.0           # back, front of faceplate
HEAD_Z0, HEAD_Z1 = -5.0, 46.0
HEAD_Y = 20.25                          # half width: the round wrist hubs stick out like cheeks
HEAD_R = 12.0                           # the cuteness parameter
FACE_T = 3.0
OLED_Z, OLED_WIN = 31.0, (25.0, 13.0)   # window centre height, (width, height)
CAM_Z, CAM_LENS_D = 9.0, 14.0           # 32 x 32 mm USB camera board, lens centre height
GRIP_AX = (40.0, -44.5)                 # gripper servo axis (x, z): level with the jaw bar, so it closes straight
BEAK_X0, BEAK_X1 = 62.0, 102.0          # fixed upper beak
BEAK_Z = -38.0                          # underside of the fixed beak (the grip surface)
JAW_TIP_X = 98.0

# ============================================================== helpers
def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])

def circ(r, x=0, y=0):
    return CrossSection.circle(r, SEG).translate([x, y])

def sphere(r, p):
    return Manifold.sphere(r, 24).translate(p)

def rbox(x0, x1, y0, y1, z0, z1, r):
    r = min(r, (x1 - x0) / 2 - 1e-3, (y1 - y0) / 2 - 1e-3, (z1 - z0) / 2 - 1e-3)
    return Manifold.batch_hull([sphere(r, (x, y, z)) for x in (x0 + r, x1 - r) for y in (y0 + r, y1 - r) for z in (z0 + r, z1 - r)])

def ycyl(r, y0, y1, x=0.0, z=0.0, seg=SEG):
    return Manifold.cylinder(y1 - y0, r, r, seg).rotate([-90, 0, 0]).translate([x, y0, z])

def ydisc(r, y0, y1, x=0.0, z=0.0, f=1.6):
    """Disc along y with softly rounded rims (the joint hubs)."""
    prof = CrossSection.batch_hull([CrossSection.square([0.01, y1 - y0]), circ(f, r - f, f), circ(f, r - f, y1 - y0 - f)])
    return prof.revolve(SEG).rotate([-90, 0, 0]).translate([x, y0, z])

def warp(m, f):
    return m.warp_batch(lambda p: np.stack(f(p[:, 0], p[:, 1], p[:, 2]), 1))

def slab_y(y0, y1):
    return box(-999, 999, y0, y1, -999, 999)

def servo_env(clr=S_CLR, hub=True):
    """Servo envelope in the servo frame (pocket cutter)."""
    e = box(-(S_L - S_OFF) - clr, S_OFF + clr, -S_W / 2 - clr, S_W / 2 + clr, -S_H - clr, 0.01)
    if hub:
        e = e + Manifold.cylinder(S_HUB + 6, 7.5, 7.5, SEG).translate([0, 0, -0.01])
    return e

def to_link(m, L):      # servo frame -> link frame (axis at x = L, body toward -x)
    return warp(m, lambda x, y, z: (x + L, z + S_MID, -y))

def to_tower(m, h):     # servo frame -> turntable frame (axis at height h, body hanging down)
    return warp(m, lambda x, y, z: (y, z + S_MID, x + h))

def to_chin(m):         # servo frame -> head frame (gripper axis at GRIP_AX, body toward +x)
    gx, gz = GRIP_AX
    return warp(m, lambda x, y, z: (gx - x, z + S_MID, gz + y))

LID_PTS = ((-24, 11), (-24, -11), (8, 11), (8, -11))     # lid screws, relative to the axis (along body, across)

def horn_cut(y_in, depth=HORN_T, x=0.0, z=0.0):
    """Disc-horn recess into a drive cheek whose inner face is at y_in (cheek extends +y):
    4 screw holes on the PCD + centre access hole for the M3 output screw."""
    c = ycyl(HORN_D / 2 + 0.25, y_in - 1, y_in + depth, x, z)
    for a in range(45, 360, 90):
        c = c + ycyl(HORN_HOLE / 2, y_in - 1, y_in + 30, x + HORN_PCD / 2 * np.cos(np.radians(a)),
                     z + HORN_PCD / 2 * np.sin(np.radians(a)), 16)
    return c + ycyl(3.6, y_in - 1, y_in + 30, x, z)

def lid_part(pts_xz, x_span, z_span, axis_xz):
    """Housing lid on the -y side with the bearing boss on the joint axis."""
    (x0, x1), (z0, z1) = x_span, z_span
    lid = rbox(x0, x1, Y_LID_OUT - 3, Y_CASE_BACK, z0, z1, 3.0) ^ slab_y(Y_LID_OUT, Y_CASE_BACK)
    lid = lid + ycyl(BRG_ID / 2 - 0.08, Y_IDLE_OUT + 1.0, Y_LID_OUT + 0.01, *axis_xz)
    for x, z in pts_xz:
        lid = lid - ycyl(1.6, -99, 99, x, z, 16)
    return lid - ycyl(1.6, -99, 99, *axis_xz, 16)       # M3 through the boss into the servo back

def pilots(pts_xz):
    h = Manifold()
    for x, z in pts_xz:
        h = h + ycyl(1.1, Y_CASE_BACK - 0.01, Y_CASE_BACK + 9, x, z, 16)   # M2.5 self-tapping
    return h

def link_lid_pts(L):
    return [(L + a, b) for a, b in LID_PTS]

def side_plate(x1, r1=BODY_Z - 1.0):
    """Dark bolt-on side plate: idle cheek with bearing pocket, tapering along the link."""
    plate = CrossSection.batch_hull([circ(HUB_R), circ(r1, x1, 0)]).extrude(CHEEK_T)
    plate = warp(plate, lambda x, y, z: (x, Y_IDLE_IN - z, y))
    plate = plate - ycyl(BRG_OD / 2 + 0.1, Y_IDLE_IN - BRG_W, Y_IDLE_IN + 0.1) - ycyl(BRG_OD / 2 - 1.5, -99, 99)
    for x in (x1 * 0.6, x1):
        plate = plate - ycyl(1.6, -99, 99, x, 0, 16) - ycyl(3.0, Y_IDLE_OUT - 1, Y_IDLE_OUT + 2.0, x, 0, 20)
    return plate

# ============================================================== base dome (desk frame)
def make_base():
    prof = CrossSection.batch_hull([CrossSection.square([0.01, TT_UNDER - 0.8]), circ(4, 56, 4), circ(12, 46, 16),
                                    circ(4, 44, TT_UNDER - 0.8 - 4)])
    dome = prof.revolve(96)
    cavity = Manifold.cylinder(TT_UNDER, 39.5, 39.5, 96).translate([0, 0, 3.5])
    cradle = box(-37, 15, -16, 16, 3.5, BASE_FACE - 8)
    part = dome - cavity + cradle - servo_env(hub=False).translate([0, 0, BASE_FACE])
    for a in (45, 135, 225, 315):
        x, y = 50 * np.cos(np.radians(a)), 50 * np.sin(np.radians(a))
        part = part - Manifold.cylinder(60, 2.2, 2.2, 20).translate([x, y, -1]) - Manifold.cylinder(60, 4.5, 4.5, 24).translate([x, y, 5])
    part = part - box(-70, -30, -7, 7, 3.5, 14)            # cable mouse-hole at the back
    return part

# ============================================================== turntable + shoulder tower (z = 0 at its underside)
TOWER_LID_PTS = [(dx, SH_Z + dz) for dz, dx in LID_PTS]

def make_turntable():
    disc = Manifold.cylinder(TT_T, 49, 49, 96)
    disc = disc - Manifold.cylinder(2.5, HORN_D / 2 + 0.25, HORN_D / 2 + 0.25, SEG).translate([0, 0, -0.01])
    for a in range(45, 360, 90):
        disc = disc - Manifold.cylinder(20, HORN_HOLE / 2, HORN_HOLE / 2, 16).translate(
            [HORN_PCD / 2 * np.cos(np.radians(a)), HORN_PCD / 2 * np.sin(np.radians(a)), -1])
    disc = disc - Manifold.cylinder(20, 3.6, 3.6, 24).translate([0, 0, -1])
    disc = disc - (Manifold.cylinder(4, 50, 50, 96) - Manifold.cylinder(4, 46.5, 46.5, 96)).translate([0, 0, TT_T - 1.5])  # soft rim step
    zt1 = SH_Z + S_OFF + 4
    tower = rbox(-BODY_Z, BODY_Z, Y_CASE_BACK - 6, Y_WALL_P, TT_T - 7, zt1, ROUND) ^ slab_y(Y_CASE_BACK, Y_WALL_P)
    flare = rbox(-27, 27, Y_CASE_BACK - 6, Y_WALL_P, TT_T - 6, TT_T + 12, 6) ^ slab_y(Y_CASE_BACK, Y_WALL_P)
    part = disc + ((tower + flare) ^ box(-99, 99, -99, 99, TT_T - 1, 999))
    part = part - to_tower(servo_env(), SH_Z) - pilots(TOWER_LID_PTS)
    return part - box(-6, 6, Y_CASE_BACK - 12, Y_CASE_BACK + 10, -1, TT_T + 1)        # servo cables down

def make_shoulder_lid():
    return lid_part(TOWER_LID_PTS, (-BODY_Z + 1, BODY_Z - 1), (TT_T + 2, SH_Z + S_OFF + 3), (0.0, SH_Z))

# ============================================================== links (origin = proximal axis on the mid-plane)
def plate_end(L):
    return L - SWEEP_R - BODY_Z - 1.0          # side plate stops short of the next joint's cheek

def make_link(L):
    x_back = L - S_L + S_OFF - 4.0             # housing starts here
    neck_end = L - SWEEP_R - 2.0               # full-width part stops before the next drive cheek
    neck = rbox(SWEEP_R + 1, neck_end, Y_IDLE_IN, Y_DRIVE_OUT, -BODY_Z, BODY_Z, ROUND) ^ slab_y(Y_IDLE_IN, Y_DRIVE_OUT)
    hous = rbox(x_back, L + S_OFF + 4.0, Y_CASE_BACK - 6, Y_WALL_P, -BODY_Z, BODY_Z, ROUND) ^ slab_y(Y_CASE_BACK, Y_WALL_P)
    hub = Manifold.batch_hull([ydisc(HUB_R, Y_DRIVE_IN, Y_DRIVE_OUT),
                               rbox(HUB_R - 2, HUB_R + 14, Y_DRIVE_IN, Y_DRIVE_OUT, -BODY_Z, BODY_Z, 3)])
    body = neck + hous + hub
    body = body - box(x_back - 0.5, 999, Y_LID_OUT - 1.01, Y_CASE_BACK, -99, 99)      # room for the lid
    body = body - to_link(servo_env(), L) - horn_cut(Y_DRIVE_IN) - pilots(link_lid_pts(L))
    body = body - ycyl(SWEEP_R, Y_IDLE_IN - 1, Y_DRIVE_IN, 0, 0)
    x1 = plate_end(L)
    for x in (x1 * 0.6, x1):
        body = body - ycyl(1.25, Y_IDLE_IN - 0.01, Y_IDLE_IN + 10, x, 0, 16)
    body = body - box(SWEEP_R + 4, x_back + 2, -4, 4, -BODY_Z + 3, -BODY_Z + 9)       # cable channel
    body = body - rbox(SWEEP_R + 12, neck_end - 6, -2, 2, BODY_Z - 1.2, BODY_Z + 5, 1.9)   # top groove
    return body

def make_upper_arm():   return make_link(L1)
def make_forearm():     return make_link(L2)
def make_upper_plate(): return side_plate(plate_end(L1))
def make_fore_plate():  return side_plate(plate_end(L2))

def link_lid(L):
    return lid_part(link_lid_pts(L), (L - S_L + S_OFF - 3, L + S_OFF + 3), (-BODY_Z + 1.5, BODY_Z - 1.5), (L, 0.0))

def make_elbow_lid():   return link_lid(L1)
def make_wrist_lid():   return link_lid(L2)

# ============================================================== head (head frame = wrist axis)
CHIN_LID_PTS = [(GRIP_AX[0] - a, GRIP_AX[1] + b) for a, b in LID_PTS]
HEAD_PLATE_PTS = [(HEAD_X0 + 8, 30.0), (HEAD_X0 + 8, 4.0)]

def head_outer():
    return rbox(HEAD_X0, HEAD_X1 + HEAD_R, -HEAD_Y, HEAD_Y, HEAD_Z0, HEAD_Z1, HEAD_R) ^ box(-99, HEAD_X1 - FACE_T, -99, 99, -99, 99)

def make_head():
    outer = head_outer()
    inner = rbox(HEAD_X0 + 2.5, HEAD_X1 + 30, -HEAD_Y + 2.5, HEAD_Y - 2.5, HEAD_Z0 + 2.5, HEAD_Z1 - 2.5, HEAD_R - 2.5)
    part = outer - inner
    for ey in (-11.0, 11.0):                                                         # ears
        part = part + (sphere(7.5, (44, ey, HEAD_Z1 - 2.0)) ^ box(-99, 99, -99, 99, HEAD_Z1 - 4, 99))
    drive = Manifold.batch_hull([ydisc(HUB_R, Y_DRIVE_IN, Y_DRIVE_OUT),
                                 rbox(HEAD_X0, HEAD_X0 + 16, Y_DRIVE_IN, Y_DRIVE_OUT, HEAD_Z0 + 2, HEAD_Z1 - 12, 4)])
    gx, gz = GRIP_AX
    chin = rbox(gx - S_OFF - 4, gx + S_L - S_OFF + 4, Y_CASE_BACK - 6, Y_WALL_P, gz - S_W / 2 - 3.5, HEAD_Z0 + 6, 6) ^ slab_y(Y_CASE_BACK, Y_WALL_P)
    beak = rbox(BEAK_X0, BEAK_X1, -20, 20, BEAK_Z, BEAK_Z + 9, 4.0)
    part = part + drive + chin + beak
    # screw bosses for the idle-side plate (inside the -y wall) and the faceplate
    for x, z in HEAD_PLATE_PTS:
        part = part + (ycyl(3.5, -HEAD_Y, -HEAD_Y + 9, x, z) ^ outer)
    for z in (HEAD_Z0 + 8, HEAD_Z1 - 8):
        for y in (-HEAD_Y + 7, HEAD_Y - 7):
            part = part + (box(HEAD_X1 - FACE_T - 8, HEAD_X1 - FACE_T, y - 3.4, y + 3.4, z - 3.4, z + 3.4) ^ outer)
    part = part - horn_cut(Y_DRIVE_IN) - ycyl(SWEEP_R, Y_IDLE_IN - 1, Y_DRIVE_IN, 0, 0)
    part = part - to_chin(servo_env()) - pilots(CHIN_LID_PTS)
    for x, z in HEAD_PLATE_PTS:
        part = part - ycyl(1.25, -HEAD_Y - 1, -HEAD_Y + 9, x, z, 16)
    for z in (HEAD_Z0 + 8, HEAD_Z1 - 8):
        for y in (-HEAD_Y + 7, HEAD_Y - 7):
            part = part - Manifold.cylinder(12, 0.85, 0.85, 16).rotate([0, 90, 0]).translate([HEAD_X1 - FACE_T - 9, y, z])
    part = part - rbox(HEAD_X0 - 2, HEAD_X0 + 4, -6, 6, HEAD_Z0 + 2, HEAD_Z0 + 12, 2)   # cable entry
    part = part - rbox(gx + 8, gx + 22, -6, 6, HEAD_Z0 - 1, HEAD_Z0 + 4, 2)                # gripper cable
    return part

def make_head_plate():
    plate = Manifold.batch_hull([ydisc(HUB_R, Y_IDLE_OUT, Y_IDLE_IN),
                                 rbox(HEAD_X0, HEAD_X0 + 16, Y_IDLE_OUT, Y_IDLE_IN, HEAD_Z0 + 2, HEAD_Z1 - 12, 4)])
    plate = plate - ycyl(BRG_OD / 2 + 0.1, Y_IDLE_IN - BRG_W, Y_IDLE_IN + 0.1) - ycyl(BRG_OD / 2 - 1.5, -99, 99)
    for x, z in HEAD_PLATE_PTS:
        plate = plate - ycyl(1.6, -99, 99, x, z, 16)
    return plate

def make_chin_lid():
    gx, gz = GRIP_AX
    return lid_part(CHIN_LID_PTS, (gx - S_OFF - 3, gx + S_L - S_OFF + 3), (gz - S_W / 2 - 2.5, gz + S_W / 2 + 2.5), (gx, gz))

def make_faceplate():
    x0 = HEAD_X1 - FACE_T
    plate = (rbox(HEAD_X0, HEAD_X1 + HEAD_R, -HEAD_Y, HEAD_Y, HEAD_Z0, HEAD_Z1, HEAD_R)
             ^ rbox(HEAD_X1 - 20, HEAD_X1, -HEAD_Y, HEAD_Y, HEAD_Z0, HEAD_Z1, 2.5) ^ box(x0, 999, -99, 99, -99, 99))
    ow, oh = OLED_WIN
    plate = plate - rbox(x0 - 1, HEAD_X1 + 1, -ow / 2, ow / 2, OLED_Z - oh / 2, OLED_Z + oh / 2, 2.6)
    plate = plate - Manifold.cylinder(10, CAM_LENS_D / 2, CAM_LENS_D / 2, 40).rotate([0, 90, 0]).translate([x0 - 2, 0, CAM_Z])
    for y in (-13.5, 13.5):                                                          # blush dimples
        plate = plate - Manifold.cylinder(2, 3.0, 3.0, 32).rotate([0, 90, 0]).translate([HEAD_X1 - 0.6, y, OLED_Z - 13])
    for dy in (-14, 14):                                                             # camera posts (M2)
        for dz in (-14, 14):
            post = Manifold.cylinder(6, 2.4, 2.4, 20).rotate([0, -90, 0]).translate([x0, dy, CAM_Z + dz])
            plate = plate + post - Manifold.cylinder(8, 0.8, 0.8, 12).rotate([0, -90, 0]).translate([x0 + 0.5, dy, CAM_Z + dz])
    for z in (HEAD_Z0 + 8, HEAD_Z1 - 8):
        for y in (-HEAD_Y + 7, HEAD_Y - 7):
            plate = plate - Manifold.cylinder(10, 1.1, 1.1, 16).rotate([0, 90, 0]).translate([x0 - 2, y, z])
    return plate

def make_jaw():
    """Lower beak in the jaw link frame (origin on the gripper axis, axes = head axes):
    round hub on the gripper horn, an arm reaching forward, and a soft cross-bar that closes
    up against the fixed beak."""
    gx, gz = GRIP_AX
    tx, tz = JAW_TIP_X - gx, BEAK_Z - 6.5 - gz
    hub = ydisc(14, Y_DRIVE_IN, Y_DRIVE_OUT) - horn_cut(Y_DRIVE_IN)
    arm = Manifold.batch_hull([ydisc(10, Y_DRIVE_IN, Y_DRIVE_OUT), ydisc(6.5, Y_DRIVE_IN, Y_DRIVE_OUT, tx - 14, tz)])
    bar = rbox(tx - 18, tx + 4, -20, Y_DRIVE_OUT, tz - 6, tz + 6, 3.5)
    return hub + arm + bar

# ============================================================== fit test
def make_fit_test():
    t = box(-2, S_L + 2 * S_CLR + 2, -2, S_W + 2 * S_CLR + 2, 0, 12) - box(0, S_L + 2 * S_CLR, 0, S_W + 2 * S_CLR, 3, 20)
    disc = (Manifold.cylinder(6, 15, 15, SEG) - Manifold.cylinder(3.01, HORN_D / 2 + 0.25, HORN_D / 2 + 0.25, SEG).translate([0, 0, -0.01])
            - Manifold.cylinder(3, BRG_OD / 2 + 0.1, BRG_OD / 2 + 0.1, SEG).translate([0, 0, 3.01]))
    boss = Manifold.cylinder(8, BRG_ID / 2 - 0.08, BRG_ID / 2 - 0.08, SEG) + Manifold.cylinder(2, 9, 9, SEG)
    return t + disc.translate([70, 14, 0]) + boss.translate([100, 14, 0])

# ============================================================== export
def to_trimesh(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)

# name: (builder, print rotation [deg xyz] or None, colour)
PARTS = {
    "base": (make_base, None, "cream"),
    "turntable": (make_turntable, None, "cream"),
    "shoulder_lid": (make_shoulder_lid, [90, 0, 0], "ink"),
    "upper_arm": (make_upper_arm, [-90, 0, 0], "cream"),
    "upper_plate": (make_upper_plate, [90, 0, 0], "ink"),
    "elbow_lid": (make_elbow_lid, [90, 0, 0], "ink"),
    "forearm": (make_forearm, [-90, 0, 0], "cream"),
    "fore_plate": (make_fore_plate, [90, 0, 0], "ink"),
    "wrist_lid": (make_wrist_lid, [90, 0, 0], "ink"),
    "head": (make_head, [-90, 0, 0], "cream"),
    "head_plate": (make_head_plate, [90, 0, 0], "ink"),
    "chin_lid": (make_chin_lid, [90, 0, 0], "ink"),
    "faceplate": (make_faceplate, [0, 90, 0], "ink"),
    "jaw": (make_jaw, [-90, 0, 0], "coral"),
    "fit_test": (make_fit_test, None, "cream"),
}

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stl")
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        if f.endswith(".stl"):
            os.remove(os.path.join(out, f))
    for name, (fn, rot, _) in PARTS.items():
        m = fn()
        if rot:
            m = m.rotate(rot)
        tm = to_trimesh(m)
        tm.apply_translation([-tm.bounds[0][0] - tm.extents[0] / 2, -tm.bounds[0][1] - tm.extents[1] / 2, -tm.bounds[0][2]])
        tm.export(os.path.join(out, f"{name}.stl"))
        print(f"{name:14s} watertight={tm.is_watertight} vol={tm.volume/1000:6.1f} cm3 size={np.round(tm.extents,1)}")

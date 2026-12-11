r"""Desk case for the Raspberry Pi 4 / 5 that runs Evin: Evin logo on the lid, E-STOP and power switch.

    python cad/pi_case.py      -> stl/pi_case_base.stl, stl/pi_case_lid.stl, docs/evin_logo.svg

Both boards share the 85 x 56 mm outline and the 58 x 49 mm M2.5 hole pattern; the cut-outs are sized to
fit either (Pi 4's audio jack, Pi 5's slightly different port spacing). Room above the board for the
official Pi 5 Active Cooler or a Pi 4 heatsink + fan. Prints in one colour: the logo is sunk into the lid.
Base prints as-is; the lid prints upside down (logo face on the bed); the E-stop collar prints top down.

Power bay along the Pi's USB-C/HDMI side (Evin is headless, so the HDMI ports face into the bay):
  12 V in (5.5x2.1 panel jack) -> power rocker (KCD1) -> 12 V->5 V 5 A buck -> right-angle USB-C -> Pi
                                                    \-> E-STOP (16 mm, latching, NC) -> 12 V out to the
                                                        servo bus adapter (lead through a grommet)
The E-STOP cuts the servos' power only: the Pi keeps running, notices, and logs it. Its second
(NO) contact can go to a GPIO (config "estop_gpio") so the software knows.
Hardware: 4 x M2.5x6 self-tapping (board), 4 x M2.5x10 self-tapping (lid), 3 x M2.5x8 self-tapping
(collar, from inside), 4 rubber bumpers.
"""
import os
import numpy as np
from manifold3d import Manifold, CrossSection, FillRule
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
import trimesh

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

# ---- Raspberry Pi 4/5 board (origin = board corner by the USB-C/HDMI edge, board bottom at z = 0)
PI_L, PI_W, PI_T = 85.0, 56.0, 1.6
PI_HOLES = [(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)]
STANDOFF = 4.0                 # board bottom above the floor (room for the SD card / pins under it)
CLR = 1.0                      # gap board <-> wall
WALL, FLOOR, LID_T = 2.2, 2.0, 2.4
TOP_ROOM = 24.0                # board top -> lid underside (Active Cooler is ~ 11 mm + fan air)
R_OUT = 6.0
LOGO_DEPTH = 0.8

BAY = 34.0                     # power bay width, beside the board's USB-C / HDMI edge
IN_X0, IN_Y0 = -CLR, -CLR - BAY
IN_X1, IN_Y1 = PI_L + CLR, PI_W + CLR
# parts in the bay (x along the case, y inside the bay)
ESTOP = (19.0, IN_Y0 + BAY / 2, 16.2)    # x, y, panel hole dia (16 mm mushroom E-stop, ~35 mm deep)
ESTOP_BOSS = (15.5, 12.0, 3.0)           # boss radius, height above the lid, panel thickness at the hole
ROCKER = (44.0, 19.2, 12.9)              # x centre on the outer wall, KCD1 snap-in cut-out (panel <= 2 mm)
JACK_D = 11.2                            # 5.5x2.1 panel DC jack (DC-022B style)
GROMMET_D = 6.5                          # 12 V lead out to the bus adapter
BOARD_Z = FLOOR + STANDOFF                         # board bottom in case coordinates
H_BASE = BOARD_Z + PI_T + TOP_ROOM                 # base wall height (lid sits on top)


def rrect(x0, x1, y0, y1, r):
    return CrossSection.square([x1 - x0 - 2 * r, y1 - y0 - 2 * r]).translate([x0 + r, y0 + r]).offset(r, circular_segments=48)

def slab(cs, z0, z1):
    return cs.extrude(z1 - z0).translate([0, 0, z0])

def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])

def ycyl(r, x, z, y0, y1):
    return Manifold.cylinder(y1 - y0, r, r, 32).rotate([-90, 0, 0]).translate([x, y0, z])

def xslot(x0, x1, y0, y1, z0, z1, r=1.5):      # rounded port opening through an x-facing wall
    cs = rrect(y0, y1, z0, z1, min(r, (y1 - y0) / 2 - 0.01, (z1 - z0) / 2 - 0.01))
    return cs.extrude(x1 - x0).rotate([90, 0, 90]).translate([x0, 0, 0])

def yslot(x0, x1, y0, y1, z0, z1, r=1.5):      # ... through a y-facing wall
    cs = rrect(x0, x1, z0, z1, min(r, (x1 - x0) / 2 - 0.01, (z1 - z0) / 2 - 0.01))
    return cs.extrude(y1 - y0).rotate([90, 0, 0]).translate([0, y1, 0])


# ---- logo: Evin's pebble head (one round camera eye, duck bill) + "evin" wordmark, as 2D outlines
def text_cs(s, height, font="/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf"):
    tp = TextPath((0, 0), s, size=1.0, prop=FontProperties(fname=font))
    polys = [np.asarray(p) for p in tp.to_polygons() if len(p) > 2]
    cs = CrossSection([p.tolist() for p in polys], FillRule.EvenOdd)
    b = cs.bounds()                                 # (xmin, ymin, xmax, ymax)
    return cs.scale([height / (b[3] - b[1])] * 2).translate([0, 0])

def head_cs(h):
    """the mark, h tall, origin at its bottom-left. Returns (filled silhouette, cut-outs inside it)."""
    s = h / 20.0
    head = rrect(0, 16 * s, 2.0 * s, 20 * s, 6.5 * s)
    bill = rrect(10 * s, 22.5 * s, 4.0 * s, 10.0 * s, 2.9 * s)      # duck bill out of the face
    neck = rrect(4 * s, 10 * s, 0, 4 * s, 1.5 * s)
    shape = head + bill + neck
    eye = CrossSection.circle(3.4 * s, 48).translate([9.0 * s, 14.6 * s])
    glint = CrossSection.circle(1.05 * s, 24).translate([10.2 * s, 15.8 * s])
    mouth = rrect(16.5 * s, 23 * s, 6.65 * s, 7.35 * s, 0.34 * s)   # the bill's opening
    return shape, (eye - glint) + mouth

def logo_cs(width):
    """head mark + wordmark, `width` wide, centred on the origin; region to sink into the lid"""
    h = 20.0
    shape, holes = head_cs(h)
    word = text_cs("evin", h * 0.78).translate([22 + 4.5, 0.6])
    full = (shape - holes) + word
    b = full.bounds()
    k = width / (b[2] - b[0])
    return full.translate([-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2]).scale([k, k])

def logo_svg(path, width=240):
    cs = logo_cs(width)
    b = cs.bounds(); pad = 8
    W, H = b[2] - b[0] + 2 * pad, b[3] - b[1] + 2 * pad
    d = ""
    for poly in cs.to_polygons():
        pts = [(x - b[0] + pad, H - (y - b[1] + pad)) for x, y in poly]
        d += "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts) + " Z "
    open(path, "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.1f} {H:.1f}">'
                          f'<path d="{d}" fill="#1b1b1f" fill-rule="evenodd"/></svg>\n')


# ---- base
def make_base():
    out = rrect(IN_X0 - WALL, IN_X1 + WALL, IN_Y0 - WALL, IN_Y1 + WALL, R_OUT)
    inn = rrect(IN_X0, IN_X1, IN_Y0, IN_Y1, R_OUT - WALL)
    b = slab(out, 0, H_BASE) - slab(inn, FLOOR, H_BASE + 1)
    zt = BOARD_Z + PI_T                                         # board top
    # board standoffs + M2.5 pilot holes
    for x, y in PI_HOLES:
        b = b + Manifold.cylinder(STANDOFF, 3.0, 3.0, 32).translate([x, y, FLOOR - 0.01])
        b = b - Manifold.cylinder(STANDOFF + FLOOR - 0.6, 1.1, 1.1, 20).translate([x, y, 0.6])
    # lid screw posts in the four corners (M2.5 self-tapping from the top)
    for x, y in LID_POSTS:
        b = b + Manifold.cylinder(H_BASE - FLOOR, 3.2, 3.2, 32).translate([x, y, FLOOR - 0.01])
        b = b - Manifold.cylinder(12, 1.1, 1.1, 20).translate([x, y, H_BASE - 11.9])
    # power bay: rocker in the outer long wall (wall thinned to 1.8 mm round it for the snap clips),
    # DC jack in and 12 V lead out in the bay's end wall
    rx, rw, rh = ROCKER; zc = H_BASE / 2 + 1
    b = b - box(rx - rw / 2 - 2, rx + rw / 2 + 2, IN_Y0 - 0.4, IN_Y0 + 0.5, zc - rh / 2 - 2, zc + rh / 2 + 2)
    b = b - box(rx - rw / 2, rx + rw / 2, IN_Y0 - WALL - 1, IN_Y0 + 1, zc - rh / 2, zc + rh / 2)
    jy0 = IN_Y0 + 10
    b = b - Manifold.cylinder(WALL + 2, JACK_D / 2, JACK_D / 2, 40).rotate([0, 90, 0]).translate([IN_X1 - 1, jy0, zc + 2])
    b = b - Manifold.cylinder(WALL + 2, GROMMET_D / 2, GROMMET_D / 2, 32).rotate([0, 90, 0]).translate([IN_X1 - 1, IN_Y0 + 24, zc + 2])
    # low rib between bay and board (keeps the buck module and wires off the Pi), gap for the USB-C plug
    rib = box(IN_X0, IN_X1, -CLR - 2.0, -CLR, FLOOR - 0.01, FLOOR + 6) - box(4.0, 20.0, -CLR - 3, 0, FLOOR, FLOOR + 7)
    b = b + rib
    # zip-tie slots in the bay floor for the buck converter
    for x in (52.0, 76.0):
        for y in (IN_Y0 + 8, IN_Y0 + 24):
            b = b - box(x, x + 3.5, y - 0.9, y + 0.9, FLOOR - 1.2, FLOOR + 1)
        b = b - box(x, x + 3.5, IN_Y0 + 8, IN_Y0 + 24, FLOOR - 1.2, FLOOR - 0.6)    # tie channel under
    # x = 85 end: USB + Ethernet stacks (they stick out ~2 mm past the board)
    b = b - xslot(IN_X1 - 0.5, IN_X1 + WALL + 1, 1.0, 55.0, zt - 0.5, zt + 17.0)
    # x = 0 end: micro-SD card (under the board) + finger notch
    b = b - xslot(IN_X0 - WALL - 1, IN_X0 + 0.5, 20.0, 36.0, BOARD_Z - 2.5, BOARD_Z + 1.0, 1.0)
    # vents: low slots on the long back wall (air in), the lid vents let it out
    for i in range(9):
        x = 10 + i * 7.5
        b = b - yslot(x, x + 3.0, IN_Y1 - 0.5, IN_Y1 + WALL + 1, FLOOR + 3, FLOOR + 13, 1.4)
    # rubber bumper recesses underneath
    for x, y in ((6, IN_Y0 + 6), (PI_L - 6, IN_Y0 + 6), (6, PI_W - 6), (PI_L - 6, PI_W - 6)):
        b = b - Manifold.cylinder(0.6, 5.2, 5.2, 32).translate([x, y, -0.01])
    return b

LID_POSTS = [(IN_X0 + 3.0, IN_Y0 + 3.0), (IN_X1 - 3.0, IN_Y0 + 3.0), (IN_X0 + 3.0, IN_Y1 - 3.0), (IN_X1 - 3.0, IN_Y1 - 3.0)]


COLLAR_R = 12.6
COLLAR_SCREWS = np.radians([90, 210, 330])

def make_estop_collar():
    """raised collar the E-stop clamps into (panel bt thick), screwed onto the lid from inside"""
    ex, ey, ed = ESTOP; br, bh, bt = ESTOP_BOSS
    z0 = H_BASE + LID_T
    c = Manifold.cylinder(bh, br + 3, br, 64).translate([ex, ey, z0])
    c = c - Manifold.cylinder(bh - bt, br - 2.0, br - 2.0, 64).translate([ex, ey, z0 - 0.01])
    for a in COLLAR_SCREWS:
        x, y = ex + COLLAR_R * np.cos(a), ey + COLLAR_R * np.sin(a)
        c = c + Manifold.cylinder(bh - bt + 0.01, 2.6, 2.6, 24).translate([x, y, z0])
        c = c - Manifold.cylinder(7.5, 1.1, 1.1, 20).translate([x, y, z0 - 0.01])
    c = c - Manifold.cylinder(bh + 2, ed / 2, ed / 2, 64).translate([ex, ey, z0 - 1])
    c = c - box(ex - 1.0, ex + 1.0, ey + ed / 2 - 0.4, ey + ed / 2 + 1.6, z0 - 1, z0 + bh + 1)   # anti-rotation key
    return c

# ---- lid (in assembled position: underside at z = H_BASE)
def make_lid():
    out = rrect(IN_X0 - WALL, IN_X1 + WALL, IN_Y0 - WALL, IN_Y1 + WALL, R_OUT)
    lid = slab(out, H_BASE, H_BASE + LID_T)
    # locating lip that drops inside the walls
    lip = rrect(IN_X0 + 0.25, IN_X1 - 0.25, IN_Y0 + 0.25, IN_Y1 - 0.25, R_OUT - WALL - 0.25)
    lip_in = lip.offset(-1.6, circular_segments=32)
    lid = lid + slab(lip - lip_in, H_BASE - 3.0, H_BASE + 0.01)
    for x, y in LID_POSTS:          # clear the posts, countersunk screw holes
        lid = lid - Manifold.cylinder(4, 3.6, 3.6, 32).translate([x, y, H_BASE - 3.1])
        lid = lid - Manifold.cylinder(LID_T + 2, 1.45, 1.45, 20).translate([x, y, H_BASE - 1])
        lid = lid - Manifold.cylinder(1.6, 1.45, 2.9, 24).translate([x, y, H_BASE + LID_T - 1.59])
    # logo over the board, vents over the SoC / cooler
    lg = logo_cs(58.0).translate([PI_L / 2, 41.0])
    lid = lid - slab(lg, H_BASE + LID_T - LOGO_DEPTH, H_BASE + LID_T + 1)
    for i in range(10):
        x = 14 + i * 6.2
        lid = lid - slab(rrect(x, x + 2.6, 6.0, 25.0, 1.2), H_BASE - 1, H_BASE + LID_T + 1)
    # E-STOP sits in a separate collar (so the lid still prints flat, logo down): hole for the switch
    # body + 3 screws up through the lid into the collar
    ex, ey, ed = ESTOP; br, bh, bt = ESTOP_BOSS
    lid = lid - Manifold.cylinder(LID_T + 2, 10.0, 10.0, 64).translate([ex, ey, H_BASE - 1])
    for a in COLLAR_SCREWS:
        x, y = ex + COLLAR_R * np.cos(a), ey + COLLAR_R * np.sin(a)
        lid = lid - Manifold.cylinder(LID_T + 2, 1.45, 1.45, 20).translate([x, y, H_BASE - 1])
    word = text_cs("STOP", 4.2)
    wb = word.bounds()
    lid = lid - slab(word.translate([ex + br + 4.5 - wb[0], ey - (wb[1] + wb[3]) / 2]), H_BASE + LID_T - LOGO_DEPTH, H_BASE + LID_T + 1)
    # power symbol next to where the rocker is (on the lid edge above it)
    rx = ROCKER[0]
    ring = CrossSection.circle(2.6, 40) - CrossSection.circle(1.7, 40) - rrect(-0.9, 0.9, 0, 3, 0.2)
    bar = rrect(-0.45, 0.45, 0.2, 3.3, 0.3)
    lid = lid - slab((ring + bar).translate([rx, IN_Y0 + 5.0]), H_BASE + LID_T - LOGO_DEPTH, H_BASE + LID_T + 1)
    return lid


def to_trimesh(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "stl"), exist_ok=True)
    base, lid = make_base(), make_lid()
    assert (base ^ lid).volume() < 1.0, "lid and base overlap"
    to_trimesh(base).export(os.path.join(ROOT, "stl", "pi_case_base.stl"))
    lp = lid.rotate([180, 0, 0])                  # print logo-face down
    b = lp.bounding_box(); lp = lp.translate([0, 0, -b[2]])
    to_trimesh(lp).export(os.path.join(ROOT, "stl", "pi_case_lid.stl"))
    col = make_estop_collar()
    assert (col ^ lid).volume() < 1.0
    cp = col.rotate([180, 0, 0]); b = cp.bounding_box(); cp = cp.translate([0, 0, -b[2]])   # top face down
    to_trimesh(cp).export(os.path.join(ROOT, "stl", "pi_case_estop_collar.stl"))
    logo_svg(os.path.join(ROOT, "docs", "evin_logo.svg"))
    for n, m in (("base", base), ("lid", lid), ("estop_collar", col)):
        t = to_trimesh(m); bb = m.bounding_box()
        print(f"pi_case_{n}: watertight={t.is_watertight} pieces={len(m.decompose())} "
              f"size {bb[3]-bb[0]:.1f} x {bb[4]-bb[1]:.1f} x {bb[5]-bb[2]:.1f} mm")

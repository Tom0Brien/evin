<p align="center"><img src="docs/evin_logo.svg" alt="evin" width="260"></p>

# Evin – a cute, general-purpose desk arm (that also keeps your rice cooker on)

Evin is a 4-DOF + gripper desk robot arm built from **5 × Feetech STS3215 12 V bus servos**, 3D-printed
rounded "box" links with white side plates, and a rounded pebble head with one round **camera eye**
and a coral **duck bill** that is the gripper. It stands on a 200 mm ballasted foot so it doesn't tip
over on a desk. A Raspberry Pi runs everything: vision, skills, watchers and a secure web app with
a live **MuJoCo 3D twin** running in your browser.

[![Watch Evin in simulation: hello, tidy up, rice cooker watch](docs/evin_demo_thumb.jpg)](docs/evin_demo.mp4)

▶ **[Demo video](docs/evin_demo.mp4)** (44 s, simulation, real skill code): wave, tidy up three blocks
using the camera, press COOK, then recover from a false WARM. (Recorded before the foot was added.)

![Evin's head](docs/head_hero.jpg)

What it does out of the box:

* **Pick and place** – finds coloured blocks with the head camera and puts them in a tray side by side
  (`tidy_up`), or picks whatever you tap in the camera picture.
* **Watchers** – "look at something, act when its state changes". The built-in one watches the rice
  cooker with a small neural-net classifier and, if the switch falls back to WARM by mistake, presses
  it back to COOK (with strict safety limits, below).
* **Cute** – a round camera eye, a duck bill that waves hello, and a mood (happy, focus, surprised, sleepy,
  sad, love) shown as animated eyes on the dashboard.
* **Web app** – camera, mood, skills, jog, watchers, event log, STOP; and `/twin`, an in-browser
  MuJoCo simulation of the same robot to try things, mirror the real arm, or send a pose to it.

Everything is tested in simulation; the hardware driver is written to the STS3215 protocol but has not
been run on a physical arm yet – build carefully and use the fit test first.

## Repository

```
cad/arm_cad.py          parametric CAD (manifold3d) -> stl/*.stl         python cad/arm_cad.py
cad/verify.py           printability + assembly + joint-sweep check -> docs/cad_verification.md
cad/pi_case.py          Pi 4/5 case with E-STOP + power switch -> stl/pi_case_*.stl, docs/evin_logo.svg
stl/                    printable parts (see print list)
sim/build_urdf.py       URDF + meshes + code/evin/geometry.json from the CAD
sim/build_scene.py      MuJoCo scene: desk, cubes, tray, rice cooker with a latching COOK lever
sim/sim_robot.py        MuJoCo back-end with the same interface as the real robot
sim/test_skills.py      end-to-end tests: tidy up, press switch, watcher recovery
sim/ricecooker_env.py   Gymnasium env for a learned, vision-feedback press   (+ train_ppo.py)
sim/make_sim_dataset.py rendered ON/OFF/UNKNOWN images to test the classifier pipeline
sim/make_video.py       renders the demo video (sim/out/evin_demo.mp4)
docs/                   demo video, renders and screenshots
code/evin/              robot code: sts.py (bus driver), robot.py, kinematics.py, vision.py,
                        skills.py, watcher.py, face.py, camera.py, config.py
code/run_evin.py        starts everything (real arm, or --sim)
code/webapp/            FastAPI app + static dashboard + /twin (three.js + MuJoCo WebAssembly)
code/scripts/           setup_servos, calibrate, teach, collect_data, train_classifier, set_password, ...
code/aruco_tags_30mm.pdf  print at 100 %: tag 0 = cooker, tag 1 = tray
```

## Parts (≈ A$185–205 today, most of it the servos)

| Part | Qty | Approx. A$ | Notes |
|---|---|---|---|
| Feetech **STS3215 12 V** 30 kg·cm bus servo (C001/C018) | 5 | 120–140 | AliExpress / Waveshare (US$17–22 each). Multi-packs sold for SO-ARM100 are cheapest. |
| Waveshare **Bus Servo Adapter (A)** | 1 | 8 | USB-C to the Pi, 12 V in. Core Electronics / Little Bird stock it. |
| 12 V ≥ 5 A DC adapter, 5.5×2.1 mm | 1 | 12–15 | Each servo stalls at 2.7 A; they rarely all stall at once. |
| 32×32 mm USB camera board (28 mm hole spacing, ~70–80° FOV) | 1 | 8–12 | Any UVC camera that fits the head works. |
| 6800ZZ bearing 10×19×5 | 3 | 5 (10-pack) | Idle side of shoulder, elbow, wrist. |
| Screw kit M2 / M2.5 self-tapping / M3, 4 × M4×12 + nuts, 4 × M2.5×5 brass standoffs | 1 | 8 | |
| ~780 g of steel for the foot: steel shot or M10/M12 steel washers | – | 8–12 | Glued into the ring and centre pockets under the foot (~180 cm³; 780 g assumes they end up ~55 % full of steel). |
| 12 self-adhesive rubber bumpers, ~11 mm | 1 pack | 4 | Round the foot's rim (93 mm radius). |
| 2.5 mm zip ties | 1 pack | 3 | Cable run along the side plates. |
| Thin USB cable for the camera, 1–1.5 m | 1 | 5 | Thin and flexible: it runs over the joints with the bus cable. |
| PLA: ~0.45 kg cream, ~0.35 kg white, a little dark grey and coral | – | 20 | The foot alone is ~140 g. |
| Raspberry Pi (any 4/5; you have one) | 1 | – | |

The earlier A$150 target is reachable if you already have PLA and screws and catch a servo deal;
servo prices move a lot, so check before ordering.

## The head and gripper

One rounded "pebble" (cream) closed on one side by a white plate that is also the wrist's bearing cheek.
The camera lens looks out of a dark round eye patch (the camera board mounts behind it). The gripper
servo stands upright inside the head; its horn drives the coral lower bill, which wraps under the chin
and closes up against the fixed upper bill. The hinge is level with the upper bill, so the lower bill
swings away squarely and blocks are held just in front of the face. Both bills have a 90° groove so a
block turned 45° seats its corner instead of skating off. See `docs/head_gripper_views.jpg`.

How it handles things:

* **Picking:** beak pointing straight down, block centre 16 mm under the upper bill; the lower bill
  closes slowly (~0.6 s) and pushes the block up against it.
* **Placing:** set the block down, open, then slide the bill sideways off it before lifting (a block can
  stay wedged in the groove otherwise). Blocks go side by side across the tray (`slot_m`, 32 mm apart) so
  the beak never lands on the last one - use a tray at least ~110 mm wide.
* **Pressing switches:** beak open, head pitched 45° down (steeper automatically if the switch is too
  close for that), pressing with the tip of the rigid upper bill (the lower bill is only held by the
  gripper servo, so it would give way). The tip is its own IK point (`PRESS` in `geometry.json`). Put the
  cooker so its switch is roughly 140–200 mm from the base axis.
* **Seeing:** the camera sees the side of a block as well as its top, which drags the centre towards the
  camera; the vision code corrects for it (under 1 mm in simulation). Blobs touching the bottom edge of
  the picture are ignored.

In simulation, grasps hold 14 of 18 times with ±4 mm position error; the misses are all a block turned
45° *and* misjudged by 4 mm. Stick rubber (bike inner tube) on both bills for real-world grip.

## On the desk: the foot

The robot weighs ~0.6 kg and reaches out ~230 mm, so a bare 120 mm base is far too small: in simulation
(base sitting loose on the desk) it tipped over during an ordinary tidy-up. Evin therefore stands on
a **200 mm × 16 mm foot with ~780 g of steel** set into a ring and a centre pocket underneath, on twelve rubber
bumpers round its rim. It is sized to print on a 220 × 220 mm bed with the slicer's skirt (214 mm wide in all).

| Base | Tidy up | Arm flat out, power lost | Fast ±115° swing at 180°/s |
|---|---|---|---|
| 120 mm base alone | falls over | tips 38° | falls over |
| 200 mm foot, no steel | falls over | tips 44° | falls over |
| **200 mm foot + 600 g steel** | rocks 3.6°, stays put | 0.3° | rocks 7°, slides ~5 cm |

(This table was simulated with the earlier 200 × 8 mm foot on six bumpers and 600 g of steel; it has not been re-run for the
current foot, which is heavier and stands on twelve bumpers further out.)

Statically, with the steel, the centre of mass stays at least 46 mm inside the bumpers with the arm stretched
flat (any base angle) and 29 mm carrying 100 g at full reach (the old 200 × 8 mm foot: 25 and 5 mm). Normal moves are limited to 90°/s, but a
hard spin can still slide it on a smooth desk: for a permanent spot, use the three countersunk holes in
the foot (No. 8 wood screws) or a non-slip mat. The base bolts to the foot with 4 × M4 (push the nuts up the
hex tunnels underneath; every screw goes through the same thickness of plastic as on the old 8 mm foot, so the screw lengths are unchanged); the bus adapter sits on brass standoffs behind it. Blocks need to be at least
~112 mm from the base centre (the foot is in the way closer in); the beak can pick straight down out to
~175 mm.

## Cables

![Cable routing](docs/cable_routing.jpg)

The servo bus (daisy-chained 3-pin cable) and the camera USB cable run together up the **cable side**
(-y, the white side plates), never through a joint's middle:

* **Base:** the bus adapter sits on the foot right behind the base; its cable goes in through the hole at
  the back. Inside the base, leave a ~100 mm loop coiled loosely around the base servo (clock-spring
  style) for the ±150° yaw; it then goes up through the turntable's slot.
* **Every pitch joint (shoulder, elbow, wrist):** the cable leaves the servo through a window in its lid,
  goes once round a **post** on the near link, then to a **cable drum** screwed onto the next link's side
  plate exactly on the joint axis. Because the drum is on the axis, the joint turning only winds the cable
  a little further round the drum (r × angle, ~35 mm over the elbow's full 230°): leave that much slack
  between post and drum, and nothing ever gets stretched or pinched.
* **Along each link:** the cable lies in a groove in the side plate, held by zip ties through the paired
  slots, to the next servo's window.
* **Head:** from the wrist drum along the head plate's groove into the head, to the gripper servo and the
  camera board.

The STS3215s come with short cables; the runs between servos here are ~180–220 mm, so you may need
longer 3-pin cables. Thin, flexible cable matters more than anything else.

## Manufacturability check

`python cad/verify.py` checks every part and the whole assembly (results in
[`docs/cad_verification.md`](docs/cad_verification.md)):

* every part is watertight, one piece, fits a 220 × 220 mm bed and sits flat on it;
* walls: under 2 % of any part's area is thinner than 1.2 mm (the drum flange and small chamfers);
* supports: only `upper_arm`, `forearm`, `turntable`, `head` (~11 cm² each) and a little of `base`/`jaw`;
  use tree supports touching the build plate. Everything else prints without;
* assembled with the servos and horns modelled, no two parts overlap; every joint is swept through its
  range against the real meshes. That found real problems which are now fixed: the jaw's arm filled its
  own horn recess, a head screw boss floated free, and the joint limits allowed the links to crash into
  each other. Limits are now shoulder −15…165°, elbow −115…115°, wrist −95…90°, and the survey,
  cooker-watching and home poses were moved inside them.

![Servos inside](docs/servos_inside.jpg)

## All-black build

![All-black Evin](docs/black_full.jpg)

Only have black filament? Print every part in black: the STLs are the same, only the colour changes.
The servos are black anyway, so the only contrast left is the silver horns and the glassy camera lens,
which becomes the eye on its own. A white or silver paint-pen ring round the eye patch's raised ring
brings the face back if you want it. Black PLA in a sunny window can soften (~60 °C), so keep it out of
direct sun. To make the simulation and the 3D twin match:

```bash
python sim/build_urdf.py --theme black && python sim/build_scene.py     # --theme classic to go back
```

The choice is remembered in `sim/robot/theme.txt`. This repo is currently set to **black**. Head close-ups:
`docs/black_head_views.jpg`. The skill tests pass the same in black (the vision only looks for
saturated colours, so a black arm and foot in view don't matter).

## Pi case, with E-STOP and power switch

![Pi case](docs/pi_case.jpg)

The Pi lives next to Evin in its own case (`python cad/pi_case.py` → `stl/pi_case_base.stl`,
`pi_case_lid.stl`, `pi_case_estop_collar.stl`). It fits a Pi 4 or Pi 5 (with the Pi 5 Active Cooler),
has the Evin logo sunk into the lid (one colour, prints fine in black), vents over the cooler, and a
**power bay** beside the board:

```
12 V in (panel DC jack) ── power rocker ──┬── 12 V→5 V 5 A buck ── right-angle USB-C ── Pi
                                          └── E-STOP (NC) ── 12 V out (grommet) ── servo bus adapter
```

* **Power switch** turns everything on and off from one 12 V supply. No separate Pi supply.
* **E-STOP** (big red mushroom, latching: push to stop, twist to release) cuts the **servos' power in
  hardware**, whatever the software is doing. The arm goes limp and settles onto the desk (the foot
  keeps it upright, 0.3° tilt in the simulated limp-arm test). The Pi stays on.
* Optional: wire the E-stop's second (NO) contact between a GPIO and GND and set `"estop": {"gpio": 17}`
  in the config. The software then stops the running skill, disarms the watchers, refuses new moves
  while it's pressed, and turns the servos back on when it's released (press Home before carrying on).
* The Pi's HDMI ports face into the bay (Evin runs headless). Its USB and Ethernet face out at the back,
  next to the DC jack and the 12 V lead. The micro-SD slot is reachable at the other end.

Print: base as-is, lid logo-face down, collar top-face down. All three are watertight single pieces;
the port openings bridge, so no supports. Extra parts (≈ A$30): 16 mm latching mushroom E-stop with
1NO + 1NC contacts, KCD1 rocker switch (snap-in, 19 × 13 mm), 5.5 × 2.1 mm panel DC jack, 12 V→5 V 5 A
USB-C buck converter, short right-angle USB-C cable, 6 mm grommet, 18 AWG wire, 11 × M2.5 self-tapping
screws, 4 rubber feet. The buck converter is zip-tied through the slots in the bay floor.

## Print list (`stl/`)

Classic colours (or everything black, see above) – Cream: `base`, `turntable`, `upper_arm`, `forearm`, `head` · White: `foot`, `shoulder_lid`, `upper_plate`,
`elbow_lid`, `fore_plate`, `wrist_lid`, `head_plate`, `cable_drum` (print 3) · Dark grey: `faceplate`
(the eye) · Coral: `bill`, `jaw`.
Print **`fit_test.stl` first** – it has the servo pocket, horn pattern and bearing seat. If anything is
tight, measure your servo/horn and edit `S_OFF`, `HORN_*`, `S_CLR` at the top of `cad/arm_cad.py`, then
re-run it (and `sim/build_urdf.py` so the code and sim use the same numbers). 0.2 mm layers, 3 walls,
20–30 % infill; the STLs are already oriented for printing (the foot prints upside down, the side plates
and lids inner face down).

## Build and first run on the Pi

```bash
sudo apt install -y python3-opencv python3-numpy
python3 -m venv --system-site-packages ~/evin-venv && . ~/evin-venv/bin/activate
pip install -r code/requirements-pi.txt
cd code
python scripts/setup_servos.py      # one servo at a time: give IDs 1..5 and centre them before fitting horns
python scripts/calibrate.py         # zero + direction of each joint (pose it by hand, see the script)
python scripts/calibrate_camera.py  # optional: checkerboard intrinsics
python scripts/teach.py tray        # and: teach.py cooker, teach.py survey
python scripts/set_password.py      # dashboard login (scrypt hash only)
bash scripts/make_cert.sh           # self-signed HTTPS certificate
bash scripts/fetch_web_vendor.sh    # three.js + MuJoCo WebAssembly for the 3D twin (served locally)
python run_evin.py                  # https://<pi>.local:8443
```

Wiring: servos daisy-chain on the bus adapter; adapter USB-C → Pi; 12 V adapter → the Pi case's DC jack,
and the case's 12 V lead (through the E-STOP) → bus adapter DC jack;
camera USB → Pi (route both as in "Cables" above). To start on boot:
`sudo cp evin.service /etc/systemd/system/ && sudo systemctl enable --now evin`.

## Rice cooker watcher

1. Stick tag 0 next to the cooker's switch, `teach.py cooker` (beak open, tip of the upper bill resting on
   the lever's free end - the rigid upper bill does the pressing).
2. Collect photos: `python scripts/collect_data.py cooker` (keys o/f/u; 150+ per class, different light).
3. Train on a laptop: `python scripts/train_classifier.py --data data/cooker` → `models/cooker_state.onnx`.
4. Set `"watchers": {"cooker": {"enabled": true}}` in `code/config.json`, restart, press **Arm** in the dashboard.

Safety rules (on purpose): it only acts while armed by a person and after it has *seen* the cooker ON
since arming; a change must persist (debounce) and happen within the window after arming; at most 2
presses per arming, ≥ 2 min apart; then it verifies and raises an ALERT if the cooker didn't come back on.
Never leave a cooker unattended because a robot is watching it.

Optional learned press: `sim/ricecooker_env.py` is a Gymnasium env whose observation is only what the
real arm measures (joints + the tag in the head image); `python sim/train_ppo.py` trains a PPO policy and
`--export` writes an ONNX file. A scripted controller in the env presses 10/10 randomised cookers, which
is the baseline the policy should match.

## Try it with no hardware

```bash
pip install -r requirements-sim.txt
MUJOCO_GL=egl python sim/test_skills.py                 # RESULTS: tidy_up, press, watcher all True
cd code && EVIN_CONFIG=/tmp/evin.json python scripts/set_password.py
bash scripts/fetch_web_vendor.sh
EVIN_CONFIG=/tmp/evin.json python run_evin.py --sim --local   # http://127.0.0.1:8443
```

In `--sim` mode the dashboard drives the MuJoCo robot with the real skill code (camera stream, tap to
pick, watcher, "Trip the cooker" button), and `/twin` runs a second copy in your browser.
`MUJOCO_GL=egl python sim/make_video.py` renders the demo video (about 15 min).

![3D twin](docs/twin.png)

![Dashboard](docs/dashboard.png)

## Web app security

HTTPS only (self-signed or `tailscale cert`); one user with a salted scrypt hash; signed, expiring
`HttpOnly; Secure; SameSite=Strict` session cookie; CSRF header on every POST; 5 failed logins → 10 min
lockout; strict CSP (no inline script; `/twin` additionally allows `wasm-unsafe-eval`/`unsafe-eval`, which
MuJoCo's WebAssembly glue needs, still from this server only); every page, file, stream and twin asset
needs a session; skill names/arguments are allow-listed and joint targets clamped. **Don't port-forward
it** – use Tailscale to reach it from your phone. `config.json`, certificates, data and models are git-ignored.

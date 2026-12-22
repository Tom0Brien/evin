<p align="center"><img src="docs/evin_logo.svg" alt="evin" width="260"></p>

# Evin – a cute, general-purpose desk arm (that also keeps your rice cooker on)

Evin is a desk robot arm with five joints and a gripper, built from **6 × Feetech STS3215 12 V bus servos** and 3D-printed
parts in white and orange. Its head is a soft square with one big round **camera eye**, and its orange **duck bill** is the
gripper. The head can tilt from side to side, so the bill lines up with whatever it picks. It stands on a 200 mm weighted base, so it doesn't tip over on a desk. A Raspberry Pi runs everything: vision,
skills, watchers and a secure web app with a live **MuJoCo 3D twin** running in your browser.

![Evin](docs/evin.jpg)

[![Watch Evin in simulation: hello, tidy up, rice cooker watch](docs/evin_demo_thumb.jpg)](docs/evin_demo.mp4)

▶ **[Demo video](docs/evin_demo.mp4)** (simulation, real skill code): wave, tidy up three blocks using the camera,
press COOK, then recover from a false WARM.

What it does out of the box:

* **Pick and place** – finds coloured blocks with the head camera, turns its head to match how each one lies, and puts
  them in a tray side by side (`tidy_up`), or picks whatever you tap in the camera picture.
* **Watchers** – "look at something, act when its state changes". The built-in one watches the rice
  cooker with a small neural-net classifier and, if the switch falls back to WARM by mistake, presses
  it back to COOK (with strict safety limits, below).
* **Cute** – a round camera eye, a duck bill that waves hello, and a mood (happy, focus, surprised, sleepy,
  sad, love) shown as animated eyes on the dashboard.
* **Web app** – camera, mood, skills, jog, watchers, event log, STOP; and `/twin`, an in-browser
  MuJoCo simulation of the same robot to try things, mirror the real arm, or send a pose to it.

> **Status: designed and simulated, not yet built.** This version has not been printed, and the servo driver has not run on a
> physical arm. Print the fit test first, hold your own servo, camera and adapter board against it, and have someone who
> builds robots look the design over before you rely on it.

## Versions

* **This version: 6 servos, reviewed for assembly.** The cables now lay into the wrist from the side, and every plug fits through
  the openings it has to pass. The wrist and lower bill can slide onto their horns. The turret is stronger, the base cable
  no longer winds up, and the base and head have end stops. The head is made for the IMX179 camera. **Parts from
  commit `059f702` don't mix with these:** reprint everything except `coupling`, `neck_drive`, `neck_cable`,
  `upper_bill`, `eye_glint`, `cheek` and `pin`.
* **First 6-servo version** (commit `059f702`): adds a twist servo (`wrist_roll`) in a short wrist block behind the head. Its
  wrist opening is too small for the plugs, so don't print it.
* **mk2, 5 servos** (commit `24079ff`): the same robot without the twist, 0.4 kg lighter.
* **mk1** (up to `6f36bcc`): **don't print it.** It guessed several servo dimensions wrong. Since mk2, the parts are drawn around
  the published STS3215 model used by the open [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100).

What the sixth servo adds, in simulation (`sim/test_grasp.py`, up to 4 mm of aiming error):

| | head kept straight | head turned to match |
|---|---|---|
| 24 mm cubes lying at 0°, 20° and 45° | 47 of 54 held | **50 of 54** |
| 24 × 24 × 60 mm blocks at 30°, 60° and 90° | 7 of 54 | **43 of 54** |

(Earlier figures here were too good for the cubes: the simulated bill could sink into the block. The contact is now as hard as plastic,
and the servos push no harder than `config.py` allows.)

It costs about 100 g at the head, so the base grew by 10 mm and needs 850 g of steel to stay as steady as before.

## Repository

```
cad/design/             the CAD design (one text file per part), see cad/README.md
cad/assembly.json       where every part sits, its colour and weight
cad/ref/                bought parts, for the simulation and the clash check
cad/verify.py           printability + assembly + joint-sweep check -> docs/cad_verification.md
cad/pi_case.py          Pi 4/5 case with E-STOP + power switch -> stl/pi_case_*.stl, docs/evin_logo.svg
stl/                    printable parts, each lying the way it prints (see print list)
stl/plates/             the same parts laid out as 3MF plates, one colour each, for a 220 mm bed or bigger
sim/build_urdf.py       URDF + meshes + code/evin/geometry.json from stl/ and cad/assembly.json
sim/build_scene.py      MuJoCo scene: desk, cubes, tray, rice cooker with a latching COOK lever
sim/sim_robot.py        MuJoCo back-end with the same interface as the real robot
sim/test_skills.py      end-to-end tests: tidy up, press switch, watcher recovery
sim/test_grasp.py       how much aiming error the grip forgives, with and without the twist
sim/stability.py        does it tip? the arm standing loose on a desk, with and without its steel
sim/ricecooker_env.py   Gymnasium env for a learned, vision-feedback press   (+ train_ppo.py)
sim/make_sim_dataset.py rendered ON/OFF/UNKNOWN images to test the classifier pipeline
sim/make_video.py       renders the demo video;  sim/make_pictures.py  the pictures in this file
docs/                   demo video, renders and screenshots
code/evin/              robot code: sts.py (bus driver), robot.py, kinematics.py, vision.py,
                        skills.py, watcher.py, face.py, camera.py, config.py
code/run_evin.py        starts everything (real arm, or --sim)
code/webapp/            FastAPI app + static dashboard + /twin (three.js + MuJoCo WebAssembly)
code/scripts/           setup_servos, calibrate, teach, collect_data, train_classifier, set_password, ...
code/aruco_tags_30mm.pdf  print at 100 %: tag 0 = cooker, tag 1 = tray
```

## Parts (prices are rough, and most of it is the servos)

| Part | Qty | Approx. A$ | Notes |
|---|---|---|---|
| Feetech **STS3215 12 V** 30 kg·cm bus servo (C001/C018) | 6 | 140–165 | A 6-pack is exactly enough. |
| Waveshare **Bus Servo Adapter (A)** | 1 | 8 | USB-C to the Pi, 12 V in. Sits in Evin's tail. |
| 12 V ≥ 5 A DC adapter, 5.5×2.1 mm | 1 | 12–15 | Each servo stalls at 2.7 A; they rarely all stall at once. |
| **IMX179** autofocus USB camera board, 32 × 32 × 10.55 mm, ~75° view, with its 1 m cable | 1 | 25–40 | Lens 3–6.5 mm above the board. Boards with a tall screw-in lens don't fit this head. |
| 6800ZZ bearing 10×19×5 | 4 | 5 (10-pack) | Rollers under the turning disc. |
| ~850 g of steel: washers, nuts or shot | – | 10–15 | 170 g for each of the five bays under the base. Not optional, see below. |
| Stick-on rubber pads, 11 mm | 12 | 4 | Under the floor plate. |
| M3 screws: 40 × M3×5 (into the horns), 3 × M3×16 and 1 × M3×40 (head), 4 × M3×16 and 6 × M3×10 countersunk (neck, floor plate), 1 × M3×10 cap head (the turret's stop) | – | 6 | M3×6 can touch the servo case behind the horn. Check yours. |
| Bus servo cables, 3-pin: 2 × ~25 cm, 1 × ~20 cm | 3 | 5 | The servos' own 15 cm ones do the other joints. |
| M2×6 self-tapping, 24; M2.5×5 self-tapping, 4 | – | 3 | Servo cases; adapter board. |
| 2.5 mm zip ties | 1 pack | 3 | |
| USB extension cable | 1 | 5 | About 30 cm of the camera's 1 m cable is left outside Evin. |
| PLA: ~370 g white, ~110 g orange, ~10 g black, plus supports | – | 15 | Or everything in one colour. |
| PETG: ~230 g white | – | 8 | For the parts that hold servos: they get warm, and PLA softens at about 60 °C. |
| Raspberry Pi (any 4/5) | 1 | – | In its own case, below. |

## The head and gripper

![Head views](docs/head_views.jpg)

The head is two halves, split down the middle. They trap the camera board, the bill's servo and the root of the upper bill,
and four M3 screws and the black eye ring hold them together. At the back they close round the
flange of the **coupling**, a small disc that you first screw to the twist servo's horn; its two flats carry the twist. The upper bill is fixed; the lower bill turns on both horns
of its servo. Both have a groove, so a block turned 45° seats its corner instead of skating off.

* **Picking:** face pointing straight down, head turned so the bill closes squarely on the block, block centre 18 mm under the
  upper bill. The lower bill closes slowly (~0.6 s) and pushes the block up against it. Straight down, it reaches blocks
  about 110–170 mm from the middle of the base, and out to about 230 mm with the head tipped. The base itself is 100 mm in
  radius, so nothing closer than that counts.
* **Placing:** set the block down, open, then slide the bill sideways off it before lifting. Blocks go side by side across
  the tray (`slot_m`, 32 mm apart) so the bill never lands on the last one: use a tray at least ~110 mm wide.
* **Pressing switches:** bill open, face 25° below level, pressing with the tip of the rigid upper bill (`PRESS` in
  `geometry.json`). The head is tall, so put the switch **260–300 mm** from the middle of the base: any closer and the
  head bumps the thing the switch is on.
* **Seeing:** one picture covers about 70° of the desk around Evin, so it looks three times, turning its base 50° between looks
  (`survey_yaws_deg`), and puts the results together. The camera sees a block's sides as well as its top. The vision code works back from the outline and the known
  block height (`object_height_m`) to where the block stands, how it is turned and how long it is: within about 2 mm and 1° on
  average in simulation. A block 1.6 times longer than wide is taken across its short side. Blobs cut off by the edge of the picture are ignored.

Stick rubber (bike inner tube) on both bills for real-world grip.

**Strength.** Safety factors with a servo pushing as hard as `config.py` lets it: turret and lower bill 2.3, the head's end stop 2.4,
neck plate 2.6, forearm 4.2, wrist block 4.4, coupling 6.2, upper bill 9.8, head 11. The **turret counts on the shoulder's 75 % torque
limit**: at the servo's full stall torque it only has 1.8, so don't raise `torque_limit`. These are computed for typical
prints and one steady load, and don't cover knocks, screws, heat or wear. All pushes and twists on the head go through the twist
servo's own bearing, whose limit Feetech doesn't publish, so don't lean on the head.

**Heat.** Holding a load warms the servos. If one passes 55 °C (`max_temp_c`), Evin stops, disarms its watchers and only accepts
Home until it has cooled. Stretched out with a load, the shoulder works at about its continuous rating (1 N·m), so don't leave it there.

## On the desk: why it needs the steel

`python sim/stability.py` stands Evin loose on a desk (friction 0.6):

| | no steel (1.1 kg) | with 850 g of steel (1.9 kg) |
|---|---|---|
| Lunge out and back, 0.7 s each way | falls over | stays put |
| Spin 230° at 180°/s, arm stretched out | falls over | stays put |
| Power lost with the arm out flat | falls over | stays put |
| Hold 100 g with the arm out flat | falls over | stays put |
| Hold 200 g with the arm out flat | falls over | **falls over** |

With the steel, the centre of mass stays at least 24 mm inside the pads in every pose with an empty bill, and 11 mm
with 100 g at full stretch. So treat **100 g as the most it should carry**, and less at full reach. Glue the steel in, or bag
it, so it can't shift or rattle.

## Cables

![Inside Evin](docs/inside.jpg)

The adapter board sits in the tail. The bus cable and the camera's USB cable run together up the **cable side** (+y, the side
without the orange buttons):

* **Tail:** hold the camera cable down with a zip tie through the two slots in the floor plate, so a tug doesn't reach the head. Feed it in with
  its small 4-pin plug first; the USB plug stays outside.
* **Base:** along the slot under the turning servo, through the doorway in front of it, and up through the turning disc into the hood
  behind the shoulder servo. Leave a ~100 mm loop in the cup, between the servo and the four fences that keep it off
  the bearings. The base turns 120° each way, and the head of the M3 stop screw under the disc ends it at 123°.
* **Joints:** the plugs sit 14 mm from each axis, so a joint only swings them a little. Pass the cable over the hub with a
  small slack loop, move the joint through its whole range by hand, and check nothing pulls before you close it up.
* **Neck:** along the channel in the cable-side plate, held by two zip ties.
* **Forearm:** both servos are in it, and the cable between them runs inside under the ridged cover.
* **Wrist and twist:** over the wrist hub, then press both cables into the open slot in the side of the wrist block. They leave at its front
  into the groove in the back of the head. Coil about 30 mm of slack there. Turn the head 90° each way by hand: the cables should
  slide round the groove without pulling, and the stud behind the head should meet its stops at 93°.
* **Head:** from the groove, through the opening to the bill's servo, and up to the camera's socket.

Which cable goes where (estimates with slack): board to base 11 cm, base to shoulder 20 cm, shoulder to elbow 22 cm, elbow to wrist 9 cm,
wrist to twist 11 cm, twist to bill 16 cm. So the servos' own 15 cm cables do three of the six.

## Putting it together

* **Wrist and lower bill:** take the middle screw out of the servo's front horn first. Slide the part over both horns, put
  that screw back through the round window, then add the four M3 screws on each side.
* **Turret:** screw the M3×10 cap-head screw into the hole under the disc until its head sits flat.
* **Crush ribs:** the servo pockets have thin ribs that press on the servo. If it won't go in by hand, scrape them down.
* **Camera:** the board goes in with its **socket at the top**. The software turns the picture the right way up
  (`upside_down` in `config.py`). Before you close the head, check that the picture is sharp at 10–20 cm.

## Print list (`stl/`)

| Colour | Parts |
|---|---|
| White | `base`, `turret`, `neck_drive`, `neck_cable`, `forearm`, `forearm_cover`, `wrist`, `coupling`, `head_drive`, `head_cable`, `pin` ×4, `eye_glint` |
| Orange | `floor`, `upper_bill`, `lower_bill`, `button` ×3, `cheek` ×2 |
| Black | `eye` |

Print **`fit_test.stl` first**, in the PETG you'll use. It has the servo pocket, the horn's screw pattern, a gap that a servo with both horns must
slide into, the seat for the head's coupling, the bearing slot with its pin seat, and the camera board's slot. The STLs already lie the way they print.

* **PETG** for `turret`, `neck_drive`, `neck_cable`, `forearm`, `forearm_cover` and `wrist`; PLA for the rest.
* 0.2 mm layers. 4 walls and 20 % infill; the **turret 6 walls and 60 %**, the wrist 5 walls and 30 %, the bills 5 and 40 %, the coupling 5 and 60 %; the
  small round parts solid.
* **Supports:** the two head halves need a little, and so does the eye ring. The base
  has a long bridge over the tail and steep roofs in the steel bays; supports there are optional. Nothing else needs any.
* `base` and `floor` are 208 × 200 mm, so they just fit a 220 mm bed (6 mm to spare: turn the brim off). The plates in
  `stl/plates/` are laid out for that, and work on bigger beds too.
* Buttons, cheeks and glint press in; a drop of glue keeps them there.

Only have one filament? Print it all in that. To make the simulation and twin match an all-black build:

```bash
python sim/build_urdf.py --theme black && python sim/build_scene.py     # --theme classic to go back
```

## Manufacturability check

`python cad/verify.py` checks the print files and the whole assembly (results in
[`docs/cad_verification.md`](docs/cad_verification.md)): every part is one watertight piece and fits a 220 mm bed; no two parts,
bought ones included, overlap; every joint clears its full range (shoulder −15…195°, elbow ±105°, wrist −105…60°, twist ±90°,
bill 0…60°, base ±120°) with the others at rest; and the poses the skills use are clear. A few extreme combinations do fold the arm into
its own base, which joint limits can't rule out, so go gently with the jog sliders.

The camera's outline and total height come from its shop listing, and the adapter board's outline and holes from Waveshare. The camera's lens height
and socket place, and the adapter's socket positions, are read from the shops' photos, so check them on your own boards before you print the head.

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
  hardware**, whatever the software is doing. The arm goes limp and settles onto the desk (the weighted
  base keeps it upright in the simulated limp-arm test). The Pi stays on.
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

## Build and first run on the Pi

```bash
sudo apt install -y python3-opencv python3-numpy
python3 -m venv --system-site-packages ~/evin-venv && . ~/evin-venv/bin/activate
pip install -r code/requirements-pi.txt
cd code
python scripts/setup_servos.py      # one servo at a time: give IDs 1..6 and centre them before fitting horns
python scripts/calibrate.py         # zero + direction of each joint (pose it by hand, see the script) - needed, see below
python scripts/calibrate_camera.py  # optional: checkerboard intrinsics
python scripts/teach.py tray        # and: teach.py cooker, teach.py survey
python scripts/set_password.py      # dashboard login (scrypt hash only)
bash scripts/make_cert.sh           # self-signed HTTPS certificate
bash scripts/fetch_web_vendor.sh    # three.js + MuJoCo WebAssembly for the 3D twin (served locally)
python run_evin.py                  # https://<pi>.local:8443
```

**Coming from an older Evin?** The geometry and joint limits changed, there is a new joint, and the bill's servo is now **ID 6** (the
twist is ID 5), so run `setup_servos.py` for those two. Delete the `servos`, `skills`,
`targets` and `switches` sections of your old `code/config.json` (or start a fresh one), then run `calibrate.py` and
`teach.py` again. Don't power up with an old version's zeros and directions.

Wiring: servos daisy-chain on the bus adapter; adapter USB-C → Pi; 12 V adapter → the Pi case's DC jack,
and the case's 12 V lead (through the E-STOP) → bus adapter DC jack;
camera USB → Pi (route it as in "Cables" above). To start on boot:
`sudo cp evin.service /etc/systemd/system/ && sudo systemctl enable --now evin`.

## Rice cooker watcher

1. Put the cooker so its lever is 260–300 mm from the middle of the base. Stick tag 0 next to the switch, `teach.py cooker` (beak open, tip of the upper bill resting on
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

# Evin – a cute, general-purpose desk arm (that also keeps your rice cooker on)

Evin is a 4-DOF + gripper desk robot arm built from **5 × Feetech STS3215 12 V bus servos**, 3D-printed
rounded "box" links with white side plates, and a rounded pebble head with one round **camera eye**
and a coral **duck bill** that is the gripper. A Raspberry Pi runs everything: vision, skills, watchers and a secure web app with
a live **MuJoCo 3D twin** running in your browser.

[![Watch Evin in simulation: hello, tidy up, rice cooker watch](docs/evin_demo_thumb.jpg)](docs/evin_demo.mp4)

▶ **[Demo video](docs/evin_demo.mp4)** (44 s, simulation, real skill code): wave, tidy up three blocks
using the camera, press COOK, then recover from a false WARM.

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

## Parts (≈ A$165–185 today, most of it the servos)

| Part | Qty | Approx. A$ | Notes |
|---|---|---|---|
| Feetech **STS3215 12 V** 30 kg·cm bus servo (C001/C018) | 5 | 120–140 | AliExpress / Waveshare (US$17–22 each). Multi-packs sold for SO-ARM100 are cheapest. |
| Waveshare **Bus Servo Adapter (A)** | 1 | 8 | USB-C to the Pi, 12 V in. Core Electronics / Little Bird stock it. |
| 12 V ≥ 5 A DC adapter, 5.5×2.1 mm | 1 | 12–15 | Each servo stalls at 2.7 A; they rarely all stall at once. |
| 32×32 mm USB camera board (28 mm hole spacing, ~70–80° FOV) | 1 | 8–12 | Any UVC camera that fits the head works. |
| 6800ZZ bearing 10×19×5 | 3 | 5 (10-pack) | Idle side of shoulder, elbow, wrist. |
| Screw kit M2 / M2.5 self-tapping / M3 | 1 | 6 | |
| PLA: ~0.45 kg cream, ~0.1 kg white, a little dark grey and coral | – | 15 | |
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
* **Pressing switches:** beak open, head pitched 30° down, pressing with the tip of the rigid upper bill
  (the lower bill is only held by the gripper servo, so it would give way). The tip is its own IK point
  (`PRESS` in `geometry.json`).
* **Seeing:** the camera sees the side of a block as well as its top, which drags the centre towards the
  camera; the vision code corrects for it (under 1 mm in simulation). Blobs touching the bottom edge of
  the picture are ignored.

In simulation, grasps hold 14 of 18 times with ±4 mm position error; the misses are all a block turned
45° *and* misjudged by 4 mm. Stick rubber (bike inner tube) on both bills for real-world grip.

## Print list (`stl/`)

Cream: `base`, `turntable`, `upper_arm`, `forearm`, `head` · White: `shoulder_lid`, `upper_plate`,
`elbow_lid`, `fore_plate`, `wrist_lid`, `head_plate` · Dark grey: `faceplate` (the eye) · Coral: `bill`, `jaw`.
Print **`fit_test.stl` first** – it has the servo pocket, horn pattern and bearing seat. If anything is
tight, measure your servo/horn and edit `S_OFF`, `HORN_*`, `S_CLR` at the top of `cad/arm_cad.py`, then
re-run it (and `sim/build_urdf.py` so the code and sim use the same numbers). 0.2 mm layers, 3 walls,
20–30 % infill; the STLs are already oriented for printing.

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

Wiring: servos daisy-chain on the bus adapter; adapter USB-C → Pi; 12 V adapter → bus adapter DC jack;
camera USB → Pi. To start on boot:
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

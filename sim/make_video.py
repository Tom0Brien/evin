"""Film Evin in the MuJoCo sim with the real skill code: wave, tidy up, cooker press + watcher.

    MUJOCO_GL=egl python make_video.py            # -> out/evin_demo.mp4 (about 15 min to render)
    MUJOCO_GL=egl python make_video.py stills     # a few test frames -> out/stills.jpg
"""
import sys, os, copy, subprocess
os.environ.setdefault("MUJOCO_GL", "egl")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code")); os.chdir(HERE)
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
import numpy as np, cv2, mujoco
from sim_robot import SimRobot
from evin import config
from evin.skills import Skills
from evin.watcher import Watcher
from test_skills import teach_cooker

W, H, FPS = 1280, 720, 30
CREAM = (226, 239, 247); INK = (58, 45, 43); CORAL = (94, 111, 239)
ONLY = sys.argv[1] if len(sys.argv) > 1 else None        # "stills" = a few test frames only

class Film:
    def __init__(self, sim):
        self.sim = sim
        self.r = mujoco.Renderer(sim.m, H, W)
        self.opt = mujoco.MjvOption(); self.opt.sitegroup[:] = 0
        self.cam = mujoco.MjvCamera()
        self.title, self.caption = "", ""
        self.speed, self.t, self.next = 1.0, 0.0, 0.0
        self.pipe = None; self.view = None; self.frames = 0
        orig = sim.sleep
        def sleep(dt):
            n = max(1, int(round(dt / sim.m.opt.timestep))); h = sim.m.opt.timestep
            while n > 0:
                k = min(n, max(1, int(round((self.next - self.t) / h)))) if self.pipe else n
                orig(k * h); self.t += k * h; n -= k
                if self.pipe and self.t >= self.next - 1e-9:
                    self.emit(); self.next += self.speed / FPS
        sim.sleep = sleep

    def start(self, name, title, view):
        self.name, self.title, self.view = name, title, view
        self.tmp = os.path.join(OUT, f"{name}.part.mp4")
        self.pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", self.tmp], stdin=subprocess.PIPE)
        self.next = self.t; self.frames = 0

    def hold(self, sec):
        for _ in range(int(sec * FPS)):
            self.emit()

    def stop(self):
        self.pipe.stdin.close(); assert self.pipe.wait() == 0
        os.replace(self.tmp, os.path.join(OUT, f"{self.name}.mp4")); self.pipe = None

    def draw(self):
        v = self.view(self.frames / FPS)
        self.cam.lookat[:], self.cam.distance, self.cam.azimuth, self.cam.elevation = v
        self.r.update_scene(self.sim.d, self.cam, self.opt)
        img = self.r.render()[:, :, ::-1].copy()
        bg = img.sum(2) == 0
        img[bg] = CREAM
        # head camera inset
        hc = self.sim.frame(); hc[hc.sum(2) == 0] = (205, 222, 235)
        hc = cv2.resize(hc, (320, 240))
        x0, y0 = W - 320 - 24, H - 240 - 24
        cv2.rectangle(img, (x0 - 4, y0 - 4), (x0 + 324, y0 + 244), (250, 250, 250), -1)
        img[y0:y0 + 240, x0:x0 + 320] = hc
        cv2.putText(img, "Evin's eye", (x0 + 8, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        # titles
        cv2.putText(img, self.title, (36, 64), cv2.FONT_HERSHEY_DUPLEX, 1.3, INK, 2, cv2.LINE_AA)
        if self.caption:
            (tw, th), _ = cv2.getTextSize(self.caption, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(img, (30, 88), (30 + tw + 20, 88 + th + 20), INK, -1)
            cv2.putText(img, self.caption, (40, 88 + th + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        if self.speed > 1.01:
            cv2.putText(img, f"x{self.speed:g}", (W - 100, 60), cv2.FONT_HERSHEY_DUPLEX, 1.0, CORAL, 2, cv2.LINE_AA)
        return img

    def emit(self):
        self.pipe.stdin.write(self.draw().tobytes()); self.frames += 1

sim = SimRobot(realtime=False)
cfg = copy.deepcopy(config.DEFAULTS)
film = Film(sim)
sk = Skills(sim, cfg, log=lambda *m: None)

# teach the tray + cooker off camera (what scripts/teach.py does once on the real arm)
sk.survey(); T = sk.locate_tag(1)
cfg["targets"]["tray"]["offset"] = (np.linalg.inv(T) @ np.append(sim.d.body("tray").xpos + [0, 0, 0.012], 1))[:3].tolist()
teach_cooker(sim, sk)
mujoco.mj_resetDataKeyframe(sim.m, sim.d, 0); sim._cmd = None; mujoco.mj_forward(sim.m, sim.d)

def log(msg, level="info"):
    m = str(msg)
    if "picking" in m: film.caption = "picking up the " + m.split("picking ")[1].split(" ")[0] + " block"
    elif "placing" in m or "putting" in m: film.caption = "into the tray"
sk.log = log

desk = np.array([0.07, 0.03, 0.06])
if ONLY == "stills":
    film.start("stills", "Tidy up", lambda t: (desk, 0.62, 200, -28)); film.stop()
    imgs = []
    for q, view in (([0, 95, -75, 10, 0.3], (np.array([0.05, 0, 0.2]), 0.45, 195, -12)),
                    (cfg["skills"]["survey_pose_deg"], (np.array([0.07, 0.03, 0.06]), 0.72, 140, -28)),
                    (cfg["switches"]["cooker"]["observe_pose_deg"], (np.array([0.0, 0.15, 0.1]), 0.55, 158, -16))):
        qq = np.radians(q); sim.d.qpos[sim.qadr] = qq; sim._send(qq); mujoco.mj_forward(sim.m, sim.d)
        film.view = lambda t, v=view: v; film.frames = 0; imgs.append(film.draw())
    cv2.imwrite(os.path.join(OUT, "stills.jpg"), np.vstack([cv2.resize(i, (640, 360)) for i in imgs]))
    sys.exit()

# 1. hello
head = np.array([0.05, 0.0, 0.2])
film.start("s1_hello", "Hi, I'm Evin", lambda t: (head, 0.45 + 0.01 * t, 195 - 3 * t, -12))
film.caption = "5 bus servos, one camera eye, a duck-bill gripper"
film.hold(0.5); sk.hello(); sim.sleep(0.8); film.stop()

# 2. tidy up (vision -> pick -> place), sped up
film.start("s2_tidy", "Tidy up", lambda t: (desk, 0.72, 140 + 0.5 * t, -28))
film.speed = 3.0; film.caption = "looking for blocks"
r = sk.tidy_up("tray")
import build_scene as S
tray = sim.d.body("tray").xpos
n_in = sum(np.all(np.abs(sim.d.body(f"cube_{c}").xpos[:2] - tray[:2]) < S.TRAY_HALF) for c in ("red", "yellow", "teal"))
film.caption = f"done: {n_in} of 3 blocks in the tray"; print("in tray:", n_in)
sk.home(); sim.sleep(1.0); film.speed = 1.0; film.hold(1.0); film.stop()

# 3. rice cooker: press COOK, then a false OFF and the watcher fixes it
cook = np.array([-0.01, 0.17, 0.13])
film.start("s3_cooker", "Rice cooker watch", lambda t: (cook, 0.78, 158 - 0.3 * t, -16))
film.speed = 1.5; film.caption = "pressing COOK"
sk.press_switch("cooker"); film.caption = "cooking (red light)"; sim.sleep(1.0)
cfg["watchers"]["cooker"].update(debounce_s=0.0, min_gap_s=0)
class Truth:
    ready = True
    def predict(self, img): return ("on" if sim.on else "off"), 0.99, {}
w = Watcher("cooker", cfg["watchers"]["cooker"], sim, sk, Truth(), lambda *m: None)
w.arm()
w.tick(sim.frame()); w.tick(sim.frame()); sim.sleep(1.0)       # sees ON
film.caption = "oops - the switch falls back to WARM"; sim.trip(); sim.sleep(1.5)
film.caption = "the watcher sees it -> Evin presses COOK again"
w.tick(sim.frame()); w.tick(sim.frame())
film.caption = "back on COOK"; sim.sleep(1.5); film.speed = 1.0; film.hold(1.5); film.stop()
print("frames ok")
# join the scenes (same encoder settings, so no re-encode)
with open(os.path.join(OUT, "list.txt"), "w") as f:
    f.write("".join(f"file '{n}.mp4'\n" for n in ("s1_hello", "s2_tidy", "s3_cooker")))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", os.path.join(OUT, "list.txt"),
                "-c", "copy", os.path.join(OUT, "evin_demo.part.mp4")], check=True)
os.replace(os.path.join(OUT, "evin_demo.part.mp4"), os.path.join(OUT, "evin_demo.mp4"))
print("wrote", os.path.join(OUT, "evin_demo.mp4"))

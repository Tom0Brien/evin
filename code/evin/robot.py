"""Robot back-ends. Skills, the watcher and the web app only talk to `Robot`, so the same code
drives the real arm, the Python MuJoCo sim (sim/sim_robot.py) and is mirrored by the in-browser sim."""
import threading, time
import numpy as np
from . import kinematics as K

JOINTS = ("base_yaw", "shoulder_pitch", "elbow_pitch", "wrist_pitch", "wrist_roll", "gripper")
HOME_DEG = [0, 128, -98, -58, 0, 0]           # tucked up, face looking forward and a little down

class Robot:
    rate_hz = 50.0

    # ---- primitives each back-end implements
    def command(self, q):        raise NotImplementedError   # 6 joint targets (rad), non-blocking
    def joints(self):            raise NotImplementedError   # last commanded / measured (rad)
    def frame(self):             raise NotImplementedError   # latest BGR head-camera image or None
    def intrinsics(self):        raise NotImplementedError   # (K 3x3, dist)
    def sleep(self, dt):         time.sleep(dt)

    def __init__(self, max_speed_rad_s=np.radians(60)):
        self.lo, self.hi = K.LIMITS[:, 0].copy(), K.LIMITS[:, 1].copy()
        self.max_speed = max_speed_rad_s
        self.lock = threading.RLock()
        self.face = None                 # set by the app: evin.face.Face
        self.stop_flag = threading.Event()

    # ---- helpers
    def commanded(self):
        """Last commanded joint targets (the gripper's target, not where an object stopped it)."""
        c = getattr(self, "_cmd", None)
        return self.joints() if c is None else c.copy()

    def _send(self, q):
        self._cmd = np.asarray(q, float).copy()
        self.command(q)

    def clamp(self, q):
        return np.clip(q, self.lo, self.hi)

    def _check_stop(self):
        if self.stop_flag.is_set():
            raise RuntimeError("stopped")

    def move_joints(self, q_target, speed=None, settle=0.25):
        speed = speed or self.max_speed
        with self.lock:
            q0 = self.commanded()
            q1 = self.clamp(np.asarray(q_target, float))
            n = max(1, int(np.ceil(np.max(np.abs(q1[:-1] - q0[:-1])) / speed * self.rate_hz)))
            for t in np.linspace(0, 1, n + 1)[1:]:
                self._check_stop()
                # smooth start/stop (cosine ease) - kinder to the gears and looks friendlier
                s = 0.5 - 0.5 * np.cos(np.pi * t)
                self._send(q0 + (q1 - q0) * s)
                self.sleep(1 / self.rate_hz)
            self.sleep(settle)

    def arm_to(self, q_arm, speed=None, settle=0.25):
        q = self.commanded(); q_arm = np.asarray(q_arm, float); q[:len(q_arm)] = q_arm
        self.move_joints(q, speed, settle)

    def move_line(self, p0, p1, pitch=-np.pi / 2, speed_m_s=0.03, tool=None, twist=0.0):
        with self.lock:
            for p in K.line(p0, p1, step=speed_m_s / self.rate_hz):
                self._check_stop()
                q = self.commanded(); q[:5] = K.ik(p, pitch, tool=tool, twist=twist)
                self._send(q)
                self.sleep(1 / self.rate_hz)

    def gripper(self, opening):
        """opening in [0, 1]: 0 = closed tight, 1 = wide open."""
        lo, hi = K.G["GRIP_CLOSED_RAD"], K.G["GRIP_OPEN_RAD"]
        q = self.commanded(); q[-1] = lo + (hi - lo) * float(np.clip(opening, 0, 1))
        with self.lock:
            q0 = self.commanded()[-1]
            for t in np.linspace(0, 1, 30)[1:]:          # ~0.6 s: a slow squeeze seats the object against the upper bill
                qq = q.copy(); qq[-1] = q0 + (q[-1] - q0) * t
                self._send(qq); self.sleep(0.02)
            self.sleep(0.3)

    def home(self):
        self.move_joints(np.radians(HOME_DEG))

    def tcp(self, tool=None):
        return K.tcp(self.joints(), tool)

    def camera_pose(self):
        return K.camera_pose(self.joints())


class RealRobot(Robot):
    """6 x STS3215 on a serial bus (Waveshare Bus Servo Adapter), head USB camera.
    Bus servos report their real position and load, so joints() is measured, not assumed."""
    COUNTS = 4096 / (2 * np.pi)

    def __init__(self, cfg):
        from .sts import STSBus
        from .camera import Camera
        s = cfg["servos"]
        super().__init__(np.radians(s["max_speed_deg_s"]))
        self.cfg = s
        for i, j in enumerate(JOINTS):
            self.lo[i] = max(self.lo[i], np.radians(s[j]["min"]))
            self.hi[i] = min(self.hi[i], np.radians(s[j]["max"]))
        self.bus = STSBus(s["port"], s["baud"])
        self.enable()
        self.cam = Camera(cfg["camera"])
        self._K, self._dist = self.cam.intrinsics()
        self._q = self.read_joints()

    def to_count(self, i, q):
        c = self.cfg[JOINTS[i]]
        return int(round(c["zero"] + c["sign"] * q * self.COUNTS)) % 4096

    def to_rad(self, i, count):
        c = self.cfg[JOINTS[i]]
        d = (count - c["zero"] + 2048) % 4096 - 2048        # shortest way round
        return c["sign"] * d / self.COUNTS

    def read_joints(self):
        return np.array([self.to_rad(i, self.bus.position(self.cfg[j]["id"])) for i, j in enumerate(JOINTS)])

    def command(self, q):
        q = self.clamp(np.asarray(q, float))
        self.bus.sync_goal({self.cfg[j]["id"]: self.to_count(i, q[i]) for i, j in enumerate(JOINTS)})
        self._q = q

    def joints(self):
        # measured positions (cheap: ~1 ms per servo at 1 Mbaud); fall back to the last command
        try:
            return self.read_joints()
        except IOError:
            return self._q.copy()

    def gripper_load(self):
        return self.bus.load(self.cfg["gripper"]["id"])

    def telemetry(self):
        out = {}
        for j in JOINTS:
            try:
                out[j] = self.bus.telemetry(self.cfg[j]["id"])
            except IOError as e:
                out[j] = {"error": str(e)}
        return out

    def frame(self):
        return self.cam.read()

    def intrinsics(self):
        return self._K, self._dist

    def enable(self):
        """(re)configure and power the servos: at start-up and after the E-STOP is released"""
        s = self.cfg
        for j in JOINTS:
            c = s[j]
            if not self.bus.ping(c["id"]):
                raise IOError(f"servo {j} (id {c['id']}) not answering - check wiring/IDs")
            self.bus.set_acc(c["id"], s["acceleration"])
            self.bus.set_torque_limit(c["id"], c.get("torque_limit", 1000))
            self.bus.torque(c["id"], True)

    def relax(self):
        for j in JOINTS:
            self.bus.torque(self.cfg[j]["id"], False)

    def close(self):
        try:
            self.relax()
        finally:
            self.cam.close(); self.bus.close()

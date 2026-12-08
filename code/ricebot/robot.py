"""Robot back-ends. Everything above this layer (press controller, monitor, web app)
talks to `Robot`, so the same logic runs on the real arm and in MuJoCo (sim/sim_robot.py)."""
import threading, time
import numpy as np
from . import kinematics as K

JOINTS = ("base_yaw", "shoulder_pitch", "elbow_pitch")

class Robot:
    """Interface + shared motion helpers. Subclasses implement the five primitives."""
    rate_hz = 50.0

    # --- primitives
    def command(self, q):            raise NotImplementedError   # set joint targets (rad), non-blocking
    def joints(self):                raise NotImplementedError   # last commanded / measured q (rad)
    def frame(self):                 raise NotImplementedError   # latest raw BGR camera image (or None)
    def intrinsics(self):            raise NotImplementedError   # (K 3x3, dist)
    def sleep(self, dt):             time.sleep(dt)              # sim overrides to step physics

    # --- helpers
    def __init__(self, limits_rad, max_speed_rad_s):
        self.lo = np.array([l[0] for l in limits_rad]); self.hi = np.array([l[1] for l in limits_rad])
        self.max_speed = max_speed_rad_s
        self.lock = threading.RLock()     # one motion at a time (web UI vs monitor)

    def clamp(self, q):
        return np.clip(q, self.lo, self.hi)

    def move_joints(self, q_target, speed=None, settle=0.3):
        """Joint-space move with a speed limit, so the servos don't slam."""
        speed = speed or self.max_speed
        with self.lock:
            q0 = np.array(self.joints(), float)
            q1 = self.clamp(np.asarray(q_target, float))
            n = max(1, int(np.ceil(np.max(np.abs(q1 - q0)) / speed * self.rate_hz)))
            for t in np.linspace(0, 1, n + 1)[1:]:
                self.command(q0 + (q1 - q0) * t)
                self.sleep(1 / self.rate_hz)
            self.sleep(settle)

    def move_line(self, p0, p1, speed_m_s=0.03, elbow_up=True):
        """Straight-line finger move using IK at each waypoint."""
        with self.lock:
            pts = K.line(p0, p1, step=speed_m_s / self.rate_hz)
            for p in pts:
                q = K.ik(p, elbow_up)
                if np.any(q < self.lo - 1e-6) or np.any(q > self.hi + 1e-6):
                    raise ValueError(f"waypoint {np.round(p,3)} needs joints outside limits")
                self.command(q)
                self.sleep(1 / self.rate_hz)

    def tool(self):
        return K.tool_position(self.joints())

    def camera_pose(self):
        return K.camera_pose(self.joints())


class RealRobot(Robot):
    """3 x MG996R on a PCA9685 + USB webcam."""
    def __init__(self, cfg):
        from .pca9685 import PCA9685
        from .camera import Camera
        s = cfg["servos"]
        self.cfg = s
        limits = [np.radians([s[j]["min"], s[j]["max"]]) for j in JOINTS]
        super().__init__(limits, np.radians(s["max_speed_deg_s"]))
        self.pca = PCA9685()
        self.cam = Camera(cfg["camera"])
        self._q = np.radians(cfg["press"]["observe_pose_deg"])   # assumed start; first move is slow
        self._K, self._dist = self.cam.intrinsics()

    def servo_deg(self, j, q):
        c = self.cfg[j]
        return c["zero_deg"] + c["sign"] * np.degrees(q)

    def command(self, q):
        q = self.clamp(np.asarray(q, float))
        for j, qi in zip(JOINTS, q):
            deg = float(np.clip(self.servo_deg(j, qi), 0, 180))
            us = self.cfg["pulse_min_us"] + (self.cfg["pulse_max_us"] - self.cfg["pulse_min_us"]) * deg / 180
            self.pca.set_pulse_us(self.cfg[j]["channel"], us)
        self._q = q

    def joints(self):
        return self._q.copy()

    def frame(self):
        return self.cam.read()

    def intrinsics(self):
        return self._K, self._dist

    def relax(self):
        for j in JOINTS:
            self.pca.set_pulse_us(self.cfg[j]["channel"], 0)

    def close(self):
        self.relax(); self.cam.close()

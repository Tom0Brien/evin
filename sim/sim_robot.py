"""MuJoCo back-end implementing ricebot.robot.Robot, plus the cooker's latch logic.
Lets you run the exact Pi code (press controller, monitor, web app) against the simulation."""
import os, sys, threading
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from ricebot.robot import Robot          # noqa: E402
import build_scene as S                  # noqa: E402

COOK_ON = (1.0, 0.1, 0.1, 1); COOK_DIM = (0.3, 0.05, 0.05, 1)
WARM_ON = (1.0, 0.7, 0.1, 1); WARM_DIM = (0.3, 0.22, 0.05, 1)

class SimRobot(Robot):
    rate_hz = 50.0

    def __init__(self, scene=os.path.join(HERE, "scene.xml"), width=640, height=480, realtime=False):
        self.m = mujoco.MjModel.from_xml_path(scene)
        self.d = mujoco.MjData(self.m)
        lim = [self.m.jnt_range[self.m.joint(j).id] for j in ("base_yaw", "shoulder_pitch", "elbow_pitch")]
        super().__init__(lim, np.radians(90))
        self.w, self.h, self.realtime = width, height, realtime
        self._tls = threading.local()
        self.mlock = threading.RLock()
        self.lever_adr = self.m.jnt_qposadr[self.m.joint("lever_hinge").id]
        self.lever_jid = self.m.joint("lever_hinge").id
        self.on = False
        q0 = np.radians([0, 120, -130])
        self.d.qpos[:3] = q0; self.d.ctrl[:] = q0
        self.d.qpos[self.lever_adr] = S.LEVER_UP
        self._set_lights()
        mujoco.mj_forward(self.m, self.d)

    # ---- cooker
    def _set_lights(self):
        self.m.geom_rgba[self.m.geom("light_cook").id] = COOK_ON if self.on else COOK_DIM
        self.m.geom_rgba[self.m.geom("light_warm").id] = WARM_DIM if self.on else WARM_ON
        self.m.qpos_spring[self.lever_adr] = S.LEVER_DOWN if self.on else S.LEVER_UP

    def trip(self):
        """Simulate the cooker clicking off (the 'false off')."""
        with self.mlock:
            self.on = False; self._set_lights()

    def lever_angle(self):
        return float(self.d.qpos[self.lever_adr])

    def move_cooker(self, dx=0.0, dy=0.0, dyaw_deg=0.0):
        """Shift the whole cooker (body, lever, lights, tag) to test vision feedback."""
        with self.mlock:
            c = self.m.body("cooker").pos.copy()
            R = np.array([[np.cos(np.radians(dyaw_deg)), -np.sin(np.radians(dyaw_deg)), 0],
                          [np.sin(np.radians(dyaw_deg)), np.cos(np.radians(dyaw_deg)), 0], [0, 0, 1]])
            q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel())
            for b in ("cooker", "lever", "aruco_tag"):
                bid = self.m.body(b).id
                p = self.m.body_pos[bid]
                self.m.body_pos[bid] = c + R @ (p - c) + [dx, dy, 0]
                qq = np.zeros(4); mujoco.mju_mulQuat(qq, q, self.m.body_quat[bid]); self.m.body_quat[bid] = qq
            for g in ("light_cook", "light_warm"):
                gid = self.m.geom(g).id
                p = self.m.geom_pos[gid]
                self.m.geom_pos[gid] = c + R @ (p - c) + [dx, dy, 0]
            mujoco.mj_forward(self.m, self.d)

    # ---- Robot primitives
    def command(self, q):
        with self.mlock:
            self.d.ctrl[:] = self.clamp(np.asarray(q, float))

    def joints(self):
        return self.d.qpos[:3].copy()

    def sleep(self, dt):
        with self.mlock:
            for _ in range(max(1, int(round(dt / self.m.opt.timestep)))):
                mujoco.mj_step(self.m, self.d)
                if not self.on and self.lever_angle() < S.LATCH_AT:
                    self.on = True; self._set_lights()
        if self.realtime:
            import time; time.sleep(dt)

    def _renderer(self):
        r = getattr(self._tls, "r", None)
        if r is None:
            r = self._tls.r = mujoco.Renderer(self.m, self.h, self.w)
        return r

    def frame(self, camera="wrist"):
        with self.mlock:
            r = self._renderer(); r.update_scene(self.d, camera)
            return r.render()[:, :, ::-1].copy()

    def intrinsics(self):
        fovy = self.m.cam_fovy[self.m.camera("wrist").id]
        f = (self.h / 2) / np.tan(np.radians(fovy) / 2)
        return np.array([[f, 0, self.w / 2], [0, f, self.h / 2], [0, 0, 1]]), np.zeros(5)

    def lever_tip(self):
        return self.d.site("lever_tip").xpos.copy()

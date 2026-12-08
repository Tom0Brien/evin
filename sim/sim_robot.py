"""MuJoCo back-end implementing evin.robot.Robot, plus the rice cooker's latch logic.
Runs the real robot code (skills, watcher, web app) against the simulation."""
import os, sys, threading, time
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from evin.robot import Robot, JOINTS      # noqa: E402
import build_scene as S                   # noqa: E402

COOK_ON, COOK_DIM = (1.0, 0.1, 0.1, 1), (0.3, 0.05, 0.05, 1)
WARM_ON, WARM_DIM = (1.0, 0.7, 0.1, 1), (0.3, 0.22, 0.05, 1)

class SimRobot(Robot):
    def __init__(self, scene=os.path.join(HERE, "scene.xml"), width=640, height=480, realtime=False):
        self.m = mujoco.MjModel.from_xml_path(scene)
        self.d = mujoco.MjData(self.m)
        super().__init__(np.radians(90))
        self.lo = np.array([self.m.jnt_range[self.m.joint(j).id][0] for j in JOINTS])
        self.hi = np.array([self.m.jnt_range[self.m.joint(j).id][1] for j in JOINTS])
        self.w, self.h, self.realtime = width, height, realtime
        self._tls = threading.local()
        self.mlock = threading.RLock()
        self.qadr = [self.m.jnt_qposadr[self.m.joint(j).id] for j in JOINTS]
        self.lever_adr = self.m.jnt_qposadr[self.m.joint("lever_hinge").id]
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        self.on = False
        self._lights()
        mujoco.mj_forward(self.m, self.d)

    # ---- cooker
    def _lights(self):
        self.m.geom_rgba[self.m.geom("light_cook").id] = COOK_ON if self.on else COOK_DIM
        self.m.geom_rgba[self.m.geom("light_warm").id] = WARM_DIM if self.on else WARM_ON
        self.m.qpos_spring[self.lever_adr] = S.LEVER_DOWN if self.on else S.LEVER_UP

    def trip(self):
        with self.mlock:
            self.on = False; self._lights()
            # the latch lets go: the lever springs up (otherwise it would re-latch at once)
            self.d.qpos[self.lever_adr] = S.LEVER_UP
            self.d.qvel[self.m.jnt_dofadr[self.m.joint("lever_hinge").id]] = 0
            mujoco.mj_forward(self.m, self.d)

    def lever_angle(self):
        return float(self.d.qpos[self.lever_adr])

    def move_cooker(self, dx=0.0, dy=0.0, dyaw_deg=0.0):
        """Shift / turn the cooker (with its lever and tag) from where build_scene put it."""
        b = self.m.body("cooker").id
        if not hasattr(self, "_cooker0"):
            self._cooker0 = (self.m.body_pos[b].copy(), self.m.body_quat[b].copy())
        p0, q0 = self._cooker0
        self.m.body_pos[b] = p0 + [dx, dy, 0]
        dq = np.array([np.cos(np.radians(dyaw_deg) / 2), 0, 0, np.sin(np.radians(dyaw_deg) / 2)])
        q = np.zeros(4); mujoco.mju_mulQuat(q, dq, q0); self.m.body_quat[b] = q
        mujoco.mj_forward(self.m, self.d)

    def lever_tip(self):
        return self.d.site("lever_tip").xpos.copy()

    def object_pos(self, name):
        return self.d.body(name).xpos.copy()

    def tag_pose(self, body_geom):
        g = self.m.geom(body_geom).id
        T = np.eye(4); T[:3, :3] = self.d.geom_xmat[g].reshape(3, 3); T[:3, 3] = self.d.geom_xpos[g]
        return T

    # ---- Robot primitives
    def command(self, q):
        with self.mlock:
            self.d.ctrl[:] = self.clamp(np.asarray(q, float))

    def joints(self):
        return np.array([self.d.qpos[a] for a in self.qadr])

    def sleep(self, dt):
        with self.mlock:
            for _ in range(max(1, int(round(dt / self.m.opt.timestep)))):
                mujoco.mj_step(self.m, self.d)
                if not self.on and self.d.qpos[self.lever_adr] < S.LATCH_AT:
                    self.on = True; self._lights()
        if self.realtime:
            time.sleep(dt)

    def _renderer(self, w, h):
        key = (w, h)
        rs = getattr(self._tls, "r", None)
        if rs is None:
            rs = self._tls.r = {}
        if key not in rs:
            rs[key] = mujoco.Renderer(self.m, h, w)
        return rs[key]

    def frame(self, camera="head", w=None, h=None):
        with self.mlock:
            r = self._renderer(w or self.w, h or self.h)
            r.update_scene(self.d, camera)
            return r.render()[:, :, ::-1].copy()

    def intrinsics(self):
        fovy = self.m.cam_fovy[self.m.camera("head").id]
        f = (self.h / 2) / np.tan(np.radians(fovy) / 2)
        return np.array([[f, 0, self.w / 2], [0, f, self.h / 2], [0, 0, 1]]), np.zeros(5)

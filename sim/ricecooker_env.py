"""Gymnasium environment: flip the rice cooker switch using wrist-camera feedback.

Observation (13 floats), everything the real robot can also measure:
  joint angles (3) + last action (3) + ArUco tag features in the wrist image
  [visible, cx, cy, side, corner0 dx, dy, tilt] (7) normalised to ~[-1, 1].
  By default tag features come from projecting the tag corners through the same camera
  model the real webcam uses (fast); render_obs=True runs the real ArUco detector on
  rendered frames instead (slow, but identical to the Pi pipeline).
Action: joint deltas in [-1, 1] x 0.04 rad per 0.1 s step.
Reward: shaped distance to the lever tip, + press-down progress, +10 when the cooker latches ON.
Domain randomisation: cooker pose (+-2 cm, +-8 deg), servo gain, start pose.

    python train_ppo.py      # trains a PPO policy on top of this env
"""
import os, sys
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code"))
from sim_robot import SimRobot            # noqa: E402
from ricebot import kinematics as K       # noqa: E402
import build_scene as S                   # noqa: E402

class RiceCookerEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, render_obs=False, max_steps=150, seed=None):
        self.sim = SimRobot()
        self.render_obs = render_obs
        self.max_steps = max_steps
        self.action_space = spaces.Box(-1, 1, (3,), np.float32)
        self.observation_space = spaces.Box(-5, 5, (13,), np.float32)
        self.base_body = {b: (self.sim.m.body(b).pos.copy(), self.sim.m.body(b).quat.copy()) for b in ("cooker", "lever", "aruco_tag")}
        self.base_geom = {g: self.sim.m.geom(g).pos.copy() for g in ("light_cook", "light_warm")}
        self.Kmat, _ = self.sim.intrinsics()
        self._seed = seed
        if render_obs:
            from ricebot.vision import MarkerLocator
            self.loc = MarkerLocator({"dict": "DICT_4X4_50", "id": 0, "size_m": S.MARKER_SIZE})

    # ---------------------------------------------------------------- observation
    def _tag_corners_world(self):
        d = self.sim.d; bid = self.sim.m.body("aruco_tag").id
        R = d.xmat[bid].reshape(3, 3); p = d.xpos[bid]; s = S.MARKER_SIZE / 2
        return [p + R @ np.array(c) for c in ((-s, s, 0), (s, s, 0), (s, -s, 0), (-s, -s, 0))]

    def _tag_features(self):
        if self.render_obs:
            import cv2
            img = self.sim.frame()
            corners, ids, _ = self.loc.det.detectMarkers(img)
            if ids is None or 0 not in ids.flatten():
                return np.zeros(7)
            px = corners[list(ids.flatten()).index(0)].reshape(4, 2)
        else:
            Tc = K.camera_pose(self.sim.joints())
            Rinv, t = Tc[:3, :3].T, Tc[:3, 3]
            px = []
            for c in self._tag_corners_world():
                pc = Rinv @ (c - t)
                if pc[2] < 0.02:
                    return np.zeros(7)
                uv = self.Kmat @ (pc / pc[2])
                px.append(uv[:2])
            px = np.array(px)
            if np.any(px < 0) or np.any(px[:, 0] > self.sim.w) or np.any(px[:, 1] > self.sim.h):
                return np.zeros(7)
        c = px.mean(0); side = np.linalg.norm(px[1] - px[0])
        v = px[1] - px[0]
        return np.array([1.0, (c[0] - 320) / 320, (c[1] - 240) / 240, side / 200,
                         (px[0, 0] - c[0]) / 100, (px[0, 1] - c[1]) / 100, np.arctan2(v[1], v[0]) / np.pi])

    def _obs(self):
        return np.concatenate([self.sim.joints(), self.last_a, self._tag_features()]).astype(np.float32)

    # ---------------------------------------------------------------- episode
    def reset(self, seed=None, options=None):
        super().reset(seed=seed if seed is not None else self._seed)
        self._seed = None
        self.rng = self.np_random
        m = self.sim.m
        for b, (p, q) in self.base_body.items():
            m.body_pos[m.body(b).id] = p; m.body_quat[m.body(b).id] = q
        for g, p in self.base_geom.items():
            m.geom_pos[m.geom(g).id] = p
        mujoco.mj_resetData(m, self.sim.d)
        self.sim.on = False; self.sim._set_lights()
        self.sim.d.qpos[self.sim.lever_adr] = S.LEVER_UP
        self.sim.move_cooker(*self.rng.uniform([-0.02, -0.02, -8], [0.02, 0.02, 8]))
        kp = self.rng.uniform(20, 40)
        m.actuator_gainprm[:, 0] = kp; m.actuator_biasprm[:, 1] = -kp
        q0 = np.radians([0, 120, -130]) + self.rng.normal(0, 0.05, 3)
        self.sim.d.qpos[:3] = q0; self.sim.d.ctrl[:] = q0
        mujoco.mj_forward(m, self.sim.d)
        self.target = q0.copy(); self.last_a = np.zeros(3); self.t = 0
        self.prev_dist = self._dist()
        return self._obs(), {}

    def _dist(self):
        tip = self.sim.lever_tip() + [0, 0, 0.004]
        return np.linalg.norm(self.sim.tool() - tip)

    def step(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        self.target = self.sim.clamp(self.target + 0.04 * a)
        self.sim.command(self.target)
        was_on = self.sim.on
        self.sim.sleep(0.1)
        self.last_a = a; self.t += 1
        dist = self._dist()
        r = 5.0 * (self.prev_dist - dist) - 0.01 - 0.002 * np.sum(a ** 2)
        if dist < 0.015:   # on the lever: reward pushing it down
            r += 0.5 * max(0.0, S.LEVER_UP - self.sim.lever_angle())
        self.prev_dist = dist
        success = self.sim.on and not was_on
        if success:
            r += 10.0
        terminated = bool(self.sim.on)
        truncated = self.t >= self.max_steps
        return self._obs(), float(r), terminated, truncated, {"is_success": success, "dist": dist}

    def render(self):
        return self.sim.frame("overview")[:, :, ::-1]

"""Gymnasium environment: press the rice cooker's COOK lever with head-camera feedback (Evin mk2).

The analytic press (evin/skills.py press_switch: tag -> taught offset -> straight press) works out
of the box; this env is the "trainable" upgrade: a policy that closes the loop every 0.1 s.

Observation (14 floats), all things the real robot measures:
  joint angles q0..q3 (4) + last action (3) + cooker ArUco tag in the head image (7):
  [visible, cx, cy, side, corner0 dx, dy, tilt], normalised to about [-1, 1].
Action: velocity of the upper bill's tip in [-1, 1]^3 x 6 mm per 0.1 s step (head pitch fixed at the press pitch,
  IK does the rest - same as the real robot's move_line).
Reward: shaped distance to the lever's free end, + lever press progress, +10 when it latches ON.
Domain randomisation: cooker position (+-2 cm) and yaw (+-8 deg), servo stiffness, start pose.

    python train_ppo.py           # trains PPO on this env
"""
import os, sys
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code"))
from sim_robot import SimRobot            # noqa: E402
from evin import kinematics as K          # noqa: E402
from evin.config import DEFAULTS          # noqa: E402
import build_scene as S                   # noqa: E402

SW = DEFAULTS["switches"]["cooker"]
PITCH = np.radians(SW["pitch_deg"])
TAG_HALF = 0.015

class RiceCookerEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, max_steps=120, seed=None):
        self.sim = SimRobot()
        self.max_steps = max_steps
        self.action_space = spaces.Box(-1, 1, (3,), np.float32)
        self.observation_space = spaces.Box(-5, 5, (14,), np.float32)
        self.Kmat, _ = self.sim.intrinsics()
        self.kp0 = self.sim.m.actuator_gainprm[:4, 0].copy()
        self._seed = seed
        # episodes start hovering in front of where the lever normally is (the real arm goes there after seeing the tag)
        mujoco.mj_forward(self.sim.m, self.sim.d)
        g = self._goal(); self.start = g * [1, 1, 0] * (1 - 0.03 / np.hypot(g[0], g[1])) + [0, 0, g[2] + 0.06]

    # ---------------------------------------------------------------- observation
    def _tag_features(self):
        sim = self.sim
        g = sim.m.geom("cooker_tag_geom").id
        R, p = sim.d.geom_xmat[g].reshape(3, 3), sim.d.geom_xpos[g]
        Tc = K.camera_pose(sim.joints())
        Rinv, t = Tc[:3, :3].T, Tc[:3, 3]
        px = []
        for c in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
            pc = Rinv @ (p + R @ (TAG_HALF * np.array([c[0], c[1], 0])) - t)
            if pc[2] < 0.02:
                return np.zeros(7)
            px.append((self.Kmat @ (pc / pc[2]))[:2])
        px = np.array(px)
        if np.any(px < 0) or np.any(px[:, 0] > sim.w) or np.any(px[:, 1] > sim.h):
            return np.zeros(7)
        c = px.mean(0); v = px[1] - px[0]
        return np.array([1.0, (c[0] - sim.w / 2) / (sim.w / 2), (c[1] - sim.h / 2) / (sim.h / 2), np.linalg.norm(v) / 200,
                         (px[0, 0] - c[0]) / 100, (px[0, 1] - c[1]) / 100, np.arctan2(v[1], v[0]) / np.pi])

    def _obs(self):
        return np.concatenate([self.sim.joints()[:4], self.last_a, self._tag_features()]).astype(np.float32)

    def _goal(self):
        """The lever's free end (4 mm in from the edge, 4 mm down) - where you'd teach it."""
        tip = self.sim.lever_tip(); u = tip - self.sim.d.body("lever").xpos; u[2] = 0
        return tip + 0.004 * u / np.linalg.norm(u) - [0, 0, 0.004]

    # ---------------------------------------------------------------- episode
    def reset(self, seed=None, options=None):
        super().reset(seed=seed if seed is not None else self._seed)
        self._seed = None
        sim, m, rng = self.sim, self.sim.m, self.np_random
        mujoco.mj_resetDataKeyframe(m, sim.d, 0)
        sim.move_cooker(*rng.uniform([-0.02, -0.02, -8], [0.02, 0.02, 8]))
        sim.on = False; sim._lights(); sim.d.qpos[sim.lever_adr] = S.LEVER_UP
        kp = self.kp0 * rng.uniform(0.75, 1.25)
        m.actuator_gainprm[:4, 0] = kp; m.actuator_biasprm[:4, 1] = -kp
        q = sim.commanded(); q[:5] = K.ik(self.start + rng.uniform(-0.01, 0.01, 3), PITCH, tool=K.PRESS); q[-1] = K.G["GRIP_OPEN_RAD"]      # bill open: the rigid upper bill presses
        sim.d.qpos[sim.qadr] = q; sim._send(q)
        mujoco.mj_forward(m, sim.d)
        self.p = K.tcp(q, K.PRESS)              # commanded target for the upper bill's tip
        self.last_a = np.zeros(3); self.t = 0
        self.prev_dist = self._dist()
        return self._obs(), {}

    def _dist(self):
        return float(np.linalg.norm(self.sim.tcp(K.PRESS) - self._goal()))

    def step(self, a):
        sim = self.sim
        a = np.clip(np.asarray(a, float), -1, 1)
        p = self.p + 0.006 * a
        try:
            q = sim.commanded(); q[:5] = K.ik(p, PITCH, tool=K.PRESS); sim._send(q); self.p = p
        except ValueError:
            pass                                  # unreachable: stay put (small penalty below)
        was_on = sim.on
        sim.sleep(0.1)
        self.last_a = a; self.t += 1
        dist = self._dist()
        r = 5.0 * (self.prev_dist - dist) - 0.01 - 0.002 * float(np.sum(a ** 2))
        if dist < 0.015:                          # on the lever: reward pushing it down
            r += 0.5 * max(0.0, S.LEVER_UP - sim.lever_angle())
        self.prev_dist = dist
        success = sim.on and not was_on
        if success:
            r += 10.0
        return self._obs(), float(r), bool(sim.on), self.t >= self.max_steps, {"is_success": success, "dist": dist}

    def render(self):
        return self.sim.frame("overview")[:, :, ::-1]

def scripted(env):
    """A hand-written controller (servo to above the lever, then down) - sanity check for the env
    and a baseline the learned policy should beat on badly calibrated setups."""
    g = env._goal()
    above = g + [0, 0, 0.03]
    lined_up = np.linalg.norm(env.p[:2] - g[:2]) < 0.002 and env.p[2] < above[2] + 0.004
    tgt = g - [0, 0, 0.03] if lined_up else above
    return np.clip((tgt - env.p) / 0.006, -1, 1)

if __name__ == "__main__":
    env = RiceCookerEnv(seed=0)
    ok = 0
    for ep in range(10):
        obs, _ = env.reset(); done = False; R = 0
        while not done:
            obs, r, term, trunc, info = env.step(scripted(env)); R += r; done = term or trunc
        ok += env.sim.on
        print(f"episode {ep}: on={env.sim.on} steps={env.t} return={R:.1f} tag_visible_at_end={obs[7]:.0f}")
    print(f"scripted success {ok}/10")

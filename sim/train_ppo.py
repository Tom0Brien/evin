"""Train a vision-feedback press policy with PPO in MuJoCo.

    pip install mujoco gymnasium stable-baselines3 torch
    MUJOCO_GL=egl python train_ppo.py --steps 1000000        # ~1 h on a laptop CPU
    python train_ppo.py --eval models/ppo_ricecooker.zip      # success rate over 50 randomised cookers

The default robot code uses the analytic press (evin/skills.py press_switch), which works out of
the box. This learned policy is the optional upgrade path: it closes the loop on the head-camera
tag features every 0.1 s, so it tolerates calibration error and levers that need a slide/hook.
Export with --export to get an ONNX policy that the Pi can run with OpenCV (no PyTorch).
"""
import argparse, os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from ricecooker_env import RiceCookerEnv

HERE = os.path.dirname(os.path.abspath(__file__))

def make(seed):
    def f():
        return RiceCookerEnv(seed=seed)
    return f

def train(steps, n_envs, out):
    Vec = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    env = Vec([make(i) for i in range(n_envs)])
    model = PPO("MlpPolicy", env, n_steps=512, batch_size=1024, learning_rate=3e-4, gamma=0.98,
                ent_coef=0.003, policy_kwargs=dict(net_arch=[128, 128]), verbose=1)
    model.learn(total_timesteps=steps)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    model.save(out)
    print("saved", out)
    return model

def evaluate(path, episodes=50):
    model = PPO.load(path)
    env = RiceCookerEnv(seed=1234)
    ok = 0
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        ok += int(env.sim.on)
    print(f"success {ok}/{episodes}")
    return ok / episodes

def export(path):
    import torch
    model = PPO.load(path)
    class Actor(torch.nn.Module):
        def __init__(self, p):
            super().__init__(); self.p = p
        def forward(self, x):
            return self.p.action_net(self.p.mlp_extractor.forward_actor(self.p.features_extractor(x)))
    a = Actor(model.policy).eval()
    out = path.replace(".zip", ".onnx")
    torch.onnx.export(a, torch.zeros(1, 14), out, input_names=["obs"], output_names=["action"], dynamo=False)
    print("exported", out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=os.path.join(HERE, "models", "ppo_ricecooker.zip"))
    ap.add_argument("--eval"); ap.add_argument("--export")
    ap.add_argument("--episodes", type=int, default=50)
    a = ap.parse_args()
    if a.eval:
        evaluate(a.eval, a.episodes)
    elif a.export:
        export(a.export)
    else:
        train(a.steps, a.envs, a.out)

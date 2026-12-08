"""Start Evin: robot + face + skills + watchers + the secure web app.

    python run_evin.py                    # the real arm (Pi, STS3215 bus, camera, OLED)
    python run_evin.py --sim              # same code against the MuJoCo scene (any PC; pip install mujoco)
    python run_evin.py --sim --local      # plain http://127.0.0.1:8443 for trying it on one machine

The web app needs a password first: python scripts/set_password.py
"""
import argparse, os, sys, threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="run against the MuJoCo simulation")
    ap.add_argument("--local", action="store_true", help="bind 127.0.0.1 without TLS (testing on this machine only)")
    ap.add_argument("--port", type=int)
    a = ap.parse_args()

    from evin import config
    from evin.face import Face, SSD1306
    from evin.skills import Skills
    from evin.watcher import Brain
    from evin.vision import StateClassifier
    cfg = config.load()
    classifiers, sim = {}, None

    if a.sim:
        os.environ.setdefault("MUJOCO_GL", "egl")
        sys.path.insert(0, os.path.join(HERE, "..", "sim"))
        from sim_robot import SimRobot
        robot = sim = SimRobot(realtime=False)
        _teach_sim(cfg, sim)
        sim.realtime = True
        robot.face = Face()
        cfg["camera"]["rotate_display"] = "none"
        class Truth:       # the sim knows the cooker state; stands in for the trained net
            ready = True
            def predict(self, img): return ("on" if sim.on else "off"), 0.99, {}
        classifiers["cooker"] = Truth()
    else:
        from evin.robot import RealRobot
        robot = RealRobot(cfg)
        oled = None
        if cfg["face"]["enabled"]:
            try:
                oled = SSD1306(address=cfg["face"]["i2c_address"])
            except Exception as e:
                print("OLED not found, face runs headless:", e)
        robot.face = Face(oled)
        for name, w in cfg["watchers"].items():
            path = os.path.join(HERE, w["onnx"])
            if w.get("enabled") and os.path.exists(path):
                classifiers[name] = StateClassifier(path, w["labels"])
            elif w.get("enabled"):
                print(f"watcher {name}: no model at {path} yet - train one (scripts/train_classifier.py)")

    robot.face.start()
    skills = Skills(robot, cfg)
    brain = Brain(robot, skills, cfg, classifiers)
    skills.log = brain.log
    threading.Thread(target=brain.loop, daemon=True).start()
    brain.run_skill("home", {})

    from webapp.app import create_app
    import uvicorn
    app = create_app(robot, brain, cfg, mode="sim" if a.sim else "real", sim=sim)
    web = cfg["web"]
    port = a.port or web["port"]
    if a.local:
        print(f"Evin ({'sim' if a.sim else 'real'}) on http://127.0.0.1:{port}  (local only, no TLS)")
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    else:
        cert, key = (os.path.join(HERE, web[k]) for k in ("certfile", "keyfile"))
        if not (os.path.exists(cert) and os.path.exists(key)):
            sys.exit("No TLS certificate. Run: bash scripts/make_cert.sh   (or use --local on this machine)")
        uvicorn.run(app, host=web["host"], port=port, ssl_certfile=cert, ssl_keyfile=key, log_level="warning")

def _teach_sim(cfg, sim):
    """Do in the sim what scripts/teach.py does on the real arm (tray target + cooker lever),
    at full simulation speed, then reset the scene."""
    import numpy as np, mujoco
    from evin.skills import Skills
    from test_skills import teach_cooker
    sk = Skills(sim, cfg, log=lambda *m: None)
    sk.survey()
    T = sk.locate_tag(cfg["targets"]["tray"]["tag"])
    cfg["targets"]["tray"]["offset"] = (np.linalg.inv(T) @ np.append(sim.d.body("tray").xpos + [0, 0, 0.012], 1))[:3].round(4).tolist()
    teach_cooker(sim, sk)
    mujoco.mj_resetDataKeyframe(sim.m, sim.d, 0)
    sim._cmd = None
    mujoco.mj_forward(sim.m, sim.d)
    print("sim: taught tray", cfg["targets"]["tray"]["offset"], "and cooker", cfg["switches"]["cooker"]["offset"])

if __name__ == "__main__":
    main()

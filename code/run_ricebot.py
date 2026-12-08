"""Start everything: camera + classifier + monitor thread + HTTPS dashboard.

    python run_ricebot.py            # real robot on the Pi
    python run_ricebot.py --sim      # same app driving the MuJoCo simulation (needs ../sim + mujoco);
                                     # while armed, the sim cooker 'falsely' clicks off every
                                     # --trip-every seconds so you can watch the recovery
"""
import argparse, os, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ricebot import config
from ricebot.vision import MarkerLocator, StateClassifier
from ricebot.press import PressController
from ricebot.monitor import Monitor
from webapp.app import create_app

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true"); ap.add_argument("--trip-every", type=float, default=60)
    ap.add_argument("--no-tls", action="store_true", help="plain HTTP (only behind Tailscale/another TLS proxy)")
    a = ap.parse_args()
    cfg = config.load()

    if a.sim:
        sys.path.insert(0, os.path.join(HERE, "..", "sim"))
        os.environ.setdefault("MUJOCO_GL", "egl")
        from sim_robot import SimRobot
        robot = SimRobot(realtime=True)
        import build_scene
        robot.on = True; robot._set_lights()                     # a cook is already running
        robot.d.qpos[robot.lever_adr] = build_scene.LEVER_DOWN
        rot = "ccw"
        class Truth:   # until you've trained a model on sim images
            def predict(self, img): return ("on" if robot.on else "off"), 0.99, {}
        clf = Truth()
        if cfg["press"].get("lever_in_marker") is None:
            cfg["press"]["lever_in_marker"] = [0.04527, -0.03046, 0.02567]   # taught in sim/test_pipeline.py
    else:
        from ricebot.robot import RealRobot
        robot = RealRobot(cfg)
        rot = cfg["camera"]["rotate_display"]
        clf = StateClassifier(cfg["classifier"], rot, base_dir=HERE)

    press = PressController(robot, cfg, MarkerLocator(cfg["aruco"]), clf)
    mon = Monitor(robot, press, clf, cfg, log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
    press.log = mon.log
    threading.Thread(target=mon.run, daemon=True).start()
    if a.sim:
        def tripper():
            while True:
                time.sleep(a.trip_every)
                if mon.mode == "watching" and robot.on:
                    robot.trip(); mon.log("[sim] cooker clicked off")
        threading.Thread(target=tripper, daemon=True).start()

    app = create_app(robot, mon, cfg, rotate_how=rot)
    import uvicorn
    w = cfg["web"]
    tls = {} if a.no_tls else {"ssl_certfile": os.path.join(HERE, w["certfile"]), "ssl_keyfile": os.path.join(HERE, w["keyfile"])}
    print(f"dashboard: http{'' if a.no_tls else 's'}://<pi-address>:{w['port']}/")
    uvicorn.run(app, host=w["host"], port=w["port"], log_level="warning", **tls)

if __name__ == "__main__":
    main()

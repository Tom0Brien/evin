"""Settings live in code/config.json (created from these defaults; chmod 600)."""
import copy, json, os

PATH = os.environ.get("EVIN_CONFIG", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.json"))

DEFAULTS = {
    "servos": {
        # STS3215 bus id, encoder count at joint zero, direction (+1/-1), safe limits (deg).
        # Fill in with scripts/setup_servos.py (ids) and scripts/calibrate.py (zero/sign).
        # torque_limit is in 1/1000 of the servo's stall torque. The printed parts are checked for these (see README).
        "base_yaw":       {"id": 1, "zero": 2048, "sign": 1, "min": -120, "max": 120, "torque_limit": 500},
        "shoulder_pitch": {"id": 2, "zero": 2048, "sign": 1, "min": -15, "max": 195, "torque_limit": 750},
        "elbow_pitch":    {"id": 3, "zero": 2048, "sign": 1, "min": -105, "max": 105, "torque_limit": 750},
        "wrist_pitch":    {"id": 4, "zero": 2048, "sign": 1, "min": -105, "max": 60, "torque_limit": 600},
        "wrist_roll":     {"id": 5, "zero": 2048, "sign": 1, "min": -90, "max": 90, "torque_limit": 500},
        "gripper":        {"id": 6, "zero": 2048, "sign": 1, "min": 0, "max": 60, "torque_limit": 350},
        "port": "/dev/ttyACM0", "baud": 1000000, "acceleration": 40, "max_speed_deg_s": 90,
        "max_temp_c": 55,               # a hotter servo pauses the robot: PLA and PETG soften not far above this
    },
    "camera": {"device": 0, "width": 640, "height": 480,
               "fx": None, "fy": None, "cx": None, "cy": None, "hfov_deg": 63, "dist": [0, 0, 0, 0, 0],
               "upside_down": True,             # the board sits with its socket at the top of the head
               "focus": None,                   # None = autofocus; a number locks it (calibrate_camera.py does)
               "rotate_display": "none"},
    "tags": {"dict": "DICT_4X4_50", "size_m": 0.030},
    "skills": {
        "survey_pose_deg": [0, 135, -85, -105, 0, 5],
        "survey_yaws_deg": [0, -50, 50],   # one picture sees about 70 deg of the desk round Evin: turn the base and look again
        "grasp_pitch_deg": -90,
        "object_height_m": 0.024,       # height of the things you pick (top face is what the camera sees)
        "grasp_z_m": 0.013,             # TCP height when closing (centre of a 24 mm block)
        "approach_m": 0.05,
        "safe_height_m": 0.08,          # travel height between picks (low enough to keep the beak pointing down)
        "place_lift_m": 0.003,          # put it down (almost) on the surface before opening
        "target_radius_m": 0.05,
    },
    # slot_m: blocks go side by side (0, -1, +1, ... x slot_m across the robot's reach) so the beak
    # doesn't land on the one before
    "targets": {"tray": {"tag": 1, "offset": [-0.095, 0.0, 0.012], "slot_m": 0.032}},
    "switches": {
        "cooker": {"tag": 0, "offset": None, "observe_pose_deg": [96, 150, -80, -90, 0, 0],
                   "pitch_deg": -25, "approach_m": 0.03, "depth_m": 0.022,
                   "gripper": 1.0},
    },
    "watchers": {
        # generic "watch a state, act on a change" rules (see evin/watcher.py)
        "cooker": {"enabled": False, "onnx": "models/cooker_state.onnx", "labels": ["off", "on", "unknown"],
                   "observe_pose_deg": [96, 150, -80, -90, 0, 0], "trigger": {"from": "on", "to": "off"},
                   "action": {"skill": "press_switch", "args": {"name": "cooker"}}, "verify_label": "on",
                   "debounce_s": 4.0, "min_confidence": 0.85, "window_min": 25,
                   "max_actions": 2, "min_gap_s": 120},
    },
    "estop": {"gpio": None},          # BCM pin wired to the case E-STOP's NO contact (optional)
    "web": {"host": "0.0.0.0", "port": 8443, "username": "admin", "password_hash": None,
            "session_secret": None, "certfile": "certs/cert.pem", "keyfile": "certs/key.pem",
            "notify_url": None},
}

def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a

def load(path=PATH):
    cfg = copy.deepcopy(DEFAULTS)
    if os.path.exists(path):
        with open(path) as f:
            _merge(cfg, json.load(f))
    return cfg

def save(cfg, path=PATH):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
